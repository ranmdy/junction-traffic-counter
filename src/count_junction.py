"""Count vehicles and pedestrians at a junction from video.

YOLO26 detection + ByteTrack/BoT-SORT through Ultralytics. Each track's
bottom-centre point is followed through the leg zones and across the count
lines in zones.json, which gives line crossings by direction and a turning
movement (approach leg -> exit leg) per object.

    python src/count_junction.py data/raw/pie-ix-sherbrooke.webm --zones data/zones_pie_ix.json
"""
import argparse
import csv
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# COCO ids the stock YOLO26 weights use
COCO_TO_CLASS = {0: "pedestrian", 1: "bicycle", 2: "car", 3: "motorbike", 5: "bus", 7: "truck"}
CLASS_ORDER = ["car", "bus", "truck", "motorbike", "bicycle", "pedestrian"]
COLOURS = {"car": (60, 180, 255), "bus": (40, 40, 230), "truck": (0, 140, 255),
           "motorbike": (200, 0, 200), "bicycle": (0, 200, 0), "pedestrian": (255, 200, 0)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--zones", required=True, help="json with leg zones and count lines")
    p.add_argument("--model", default="yolo26s.pt")
    p.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None, help="mps, cpu, 0 ... (ultralytics picks if left out)")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--start", type=float, default=0.0, help="seconds into the video")
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--clock", default=None, help="wall-clock time of frame 0, e.g. '2017-07-09 14:19:01'")
    p.add_argument("--bin-minutes", type=int, default=15)
    p.add_argument("--min-frames", type=int, default=5, help="drop tracks shorter than this")
    p.add_argument("--out", default="outputs")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--stabilise", action="store_true",
                   help="map points back to a reference frame (handheld footage)")
    p.add_argument("--ref-time", type=float, default=0.0,
                   help="time (s) of the frame the zones were drawn on")
    return p.parse_args()


def load_zones(path, width, height):
    cfg = json.loads(Path(path).read_text())
    scale = np.array([width, height], dtype=float)
    legs = {name: (np.array(poly) * scale).astype(np.float32) for name, poly in cfg["legs"].items()}
    lines = {name: (np.array(pts) * scale).astype(float) for name, pts in cfg.get("lines", {}).items()}
    return cfg, legs, lines


def video_fps(path):
    # OpenCV reads the Pie-IX webm as 30000 fps (it trips on the 30000/1001 timebase),
    # so ask ffprobe and only fall back to OpenCV if that fails
    try:
        rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                               "stream=r_frame_rate", "-of", "csv=p=0", str(path)],
                              capture_output=True, text=True, check=True).stdout.strip()
        num, den = rate.split("/")
        return float(num) / float(den)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) or 30.0


def read_frame(path, index):
    # seeking is unreliable on this webm, so just read forward
    cap = cv2.VideoCapture(str(path))
    frame = None
    for _ in range(index + 1):
        ok, frame = cap.read()
        if not ok:
            break
    cap.release()
    return frame


def in_polygon(point, poly):
    return cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False) >= 0


def side_of_line(point, line):
    (x1, y1), (x2, y2) = line
    return np.sign((x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1))


def segments_cross(p, q, line):
    # strict crossing of the movement step p->q with the finite count line
    a, b = line
    d1, d2 = side_of_line(p, line), side_of_line(q, line)
    d3, d4 = side_of_line(a, (p, q)), side_of_line(b, (p, q))
    return d1 != d2 and d1 != 0 and d2 != 0 and d3 != d4


def riders_to_drop(boxes, classes):
    # A cyclist comes out as a person box sitting on a bicycle box. Count the
    # bike, not the rider, otherwise every cyclist is also a pedestrian.
    drop = set()
    wheels = [i for i, c in enumerate(classes) if c in (1, 3)]
    for i, c in enumerate(classes):
        if c != 0:
            continue
        x1, y1, x2, y2 = boxes[i]
        foot = ((x1 + x2) / 2, y2)
        for j in wheels:
            bx1, by1, bx2, by2 = boxes[j]
            pad = 0.15 * (bx2 - bx1)
            if bx1 - pad <= foot[0] <= bx2 + pad and by1 <= foot[1] <= by2 + 0.25 * (by2 - by1):
                drop.add(i)
                break
    return drop


class CameraMotion:
    """Tracks frame-to-reference homography so zone tests stay put if the camera moves."""

    scale = 0.5  # features at half resolution, plenty for a homography and 4x cheaper

    def __init__(self, reference_frame):
        self.orb = cv2.ORB_create(1500)
        grey = self._grey(reference_frame)
        # only use the top half (buildings, poles, trees) - the road is full of moving cars
        self.mask = np.zeros_like(grey)
        self.mask[: grey.shape[0] // 2] = 255
        self.ref_kp, self.ref_des = self.orb.detectAndCompute(grey, self.mask)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.H = np.eye(3)

    def _grey(self, frame):
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def update(self, frame):
        grey = self._grey(frame)
        kp, des = self.orb.detectAndCompute(grey, self.mask)
        if des is None or len(kp) < 20:
            return self.H
        matches = self.matcher.match(des, self.ref_des)
        if len(matches) < 20:
            return self.H
        src = np.float32([kp[m.queryIdx].pt for m in matches])
        dst = np.float32([self.ref_kp[m.trainIdx].pt for m in matches])
        H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        if H is not None and inliers.sum() >= 15:
            S = np.diag([self.scale, self.scale, 1.0])
            self.H = np.linalg.inv(S) @ H @ S
        return self.H

    def to_ref(self, pts):
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def to_frame(self, pts):
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, np.linalg.inv(self.H)).reshape(-1, 2)


def movement_type(entry, exit, leg_order):
    # legs listed clockwise seen from above; right-hand traffic (Canada)
    if entry not in leg_order or exit not in leg_order:
        return "unknown"
    step = (leg_order.index(exit) - leg_order.index(entry)) % len(leg_order)
    return {0: "U", 1: "left", 2: "through", 3: "right"}.get(step, "unknown")


def draw(frame, legs, lines, cam, live, counts_text):
    overlay = frame.copy()
    for name, poly in legs.items():
        pts = cam.to_frame(poly) if cam else poly
        cv2.polylines(overlay, [pts.astype(np.int32)], True, (255, 255, 255), 2)
        cx, cy = pts.mean(axis=0)
        cv2.putText(overlay, name, (int(cx) - 30, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    for name, line in lines.items():
        pts = cam.to_frame(line) if cam else line
        cv2.line(overlay, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), (0, 255, 255), 3)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    for tid, cls, box in live:
        x1, y1, x2, y2 = map(int, box)
        colour = COLOURS[cls]
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(frame, f"{cls} {tid}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    y = 30
    for line in counts_text:
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y += 26
    return frame


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    fps = video_fps(args.video)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    cfg, legs, lines = load_zones(args.zones, width, height)
    leg_order = cfg.get("leg_order", list(legs))
    clock0 = datetime.fromisoformat(args.clock) if args.clock else None

    model = YOLO(args.model)
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    track_classes = defaultdict(Counter)
    track_frames = defaultdict(int)
    track_zones = defaultdict(list)       # legs visited, in order, no repeats
    track_times = {}
    last_point = {}
    crossings = []
    cam = CameraMotion(read_frame(args.video, int(args.ref_time * fps))) if args.stabilise else None
    points = []
    line_events = defaultdict(list)

    start_frame = int(args.start * fps)
    end_frame = int(args.end * fps) if args.end else None
    stream = model.track(args.video, stream=True, persist=True, tracker=args.tracker, conf=args.conf,
                         imgsz=args.imgsz, classes=list(COCO_TO_CLASS), device=args.device, verbose=False)

    for frame_no, result in enumerate(stream):
        if frame_no < start_frame:
            continue
        if end_frame is not None and frame_no >= end_frame:
            break
        t = frame_no / fps
        frame = result.orig_img
        if frame_no % 300 == 0:
            print(f"  {t:5.1f} s done, {len(track_frames)} tracks so far", flush=True)
        if cam:
            cam.update(frame)

        live = []
        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.cpu().numpy().astype(int)
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)
            drop = riders_to_drop(boxes, cls_ids)
            feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
            if cam:
                feet = cam.to_ref(feet)
            for k, (tid, c) in enumerate(zip(ids, cls_ids)):
                if k in drop:
                    continue
                cls = COCO_TO_CLASS[c]
                track_classes[tid][cls] += 1
                track_frames[tid] += 1
                track_times.setdefault(tid, [t, t])[1] = t
                point = feet[k]
                points.append((tid, frame_no, round(t, 3), c, round(float(point[0]), 1), round(float(point[1]), 1)))
                for name, poly in legs.items():
                    if in_polygon(point, poly) and (not track_zones[tid] or track_zones[tid][-1] != name):
                        track_zones[tid].append(name)
                if tid in last_point:
                    for lname, line in lines.items():
                        if segments_cross(last_point[tid], point, line):
                            line_events[(tid, lname)].append((side_of_line(point, line), t, frame_no))
                last_point[tid] = point
                live.append((tid, track_classes[tid].most_common(1)[0][0], boxes[k]))

        if writer:
            # odd number of flips = currently on the far side of the line = one net crossing
            seen = Counter(track_classes[tid].most_common(1)[0][0]
                           for (tid, _), ev in line_events.items() if len(ev) % 2 == 1)
            text = [f"t = {t:5.1f} s   line crossings"] + [f"{k}: {seen[k]}" for k in CLASS_ORDER if seen[k]]
            writer.write(draw(frame, legs, lines, cam, live, text))

    if writer:
        writer.release()

    # A box that jitters on top of a line flips side every few frames (the bus does this
    # when it fills the frame). Count each track once per line: only if it ends up on the
    # other side from where it first crossed, timed at its last crossing.
    for (tid, lname), events in line_events.items():
        first_side = -events[0][0]
        side, t, frame_no = events[-1]
        if side != first_side:
            direction = cfg["line_directions"][lname]["positive" if side > 0 else "negative"]
            crossings.append({"track_id": tid, "line": lname, "direction": direction,
                              "time_s": round(t, 2), "frame": frame_no})
    crossings.sort(key=lambda c: c["time_s"])

    # class per track is the majority vote - YOLO flips between car and truck on pickups
    final_class = {tid: cnt.most_common(1)[0][0] for tid, cnt in track_classes.items()}
    keep = {tid for tid, n in track_frames.items() if n >= args.min_frames}

    def stamp(seconds):
        return (clock0 + timedelta(seconds=seconds)).isoformat(sep=" ") if clock0 else ""

    with open(out / "crossings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["track_id", "class", "line", "direction", "time_s", "clock", "frame"])
        w.writeheader()
        for c in crossings:
            if c["track_id"] in keep:
                w.writerow({**c, "class": final_class[c["track_id"]], "clock": stamp(c["time_s"])})

    movements = []
    for tid in sorted(keep):
        zones = track_zones[tid]
        entry = zones[0] if zones else ""
        exit = zones[-1] if len(zones) > 1 else ""
        movements.append({"track_id": tid, "class": final_class[tid], "entry": entry, "exit": exit,
                          "movement": movement_type(entry, exit, leg_order) if exit else "",
                          "path": ">".join(zones), "t_first_s": round(track_times[tid][0], 2),
                          "t_last_s": round(track_times[tid][1], 2), "frames": track_frames[tid]})
    with open(out / "tracks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(movements[0]) if movements else ["track_id"])
        w.writeheader()
        w.writerows(movements)

    # 15-minute bins, laid out like a manual count sheet: one row per bin and direction
    bin_s = args.bin_minutes * 60
    # align bins to the clock (14:15, 14:30...) like a count sheet, not to the start of the video
    offset = (clock0.minute * 60 + clock0.second) % bin_s if clock0 else 0
    sheet = defaultdict(Counter)
    for c in crossings:
        if c["track_id"] in keep:
            b = int((c["time_s"] + offset) // bin_s)
            sheet[(b, c["line"], c["direction"])][final_class[c["track_id"]]] += 1
    with open(out / "counts_15min.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bin_start", "line", "direction"] + CLASS_ORDER + ["total_vehicles"])
        for (b, lname, direction), cnt in sorted(sheet.items()):
            if clock0:
                label = (clock0 - timedelta(seconds=offset) + timedelta(seconds=b * bin_s)).strftime("%H:%M")
            else:
                label = f"{b * args.bin_minutes} min"
            vehicles = sum(cnt[k] for k in CLASS_ORDER if k != "pedestrian")
            w.writerow([label, lname, direction] + [cnt[k] for k in CLASS_ORDER] + [vehicles])

    # turning movement table: approach x (left, through, right, U) per class
    tmc = defaultdict(Counter)
    for m in movements:
        if m["movement"] and m["class"] != "pedestrian":
            tmc[(m["entry"], m["class"])][m["movement"]] += 1
    with open(out / "turning_movements.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["approach", "class", "left", "through", "right", "U", "total"])
        for leg in leg_order:
            for cls in CLASS_ORDER:
                cnt = tmc.get((leg, cls))
                if cnt:
                    row = [cnt[k] for k in ("left", "through", "right", "U")]
                    w.writerow([leg, cls] + row + [sum(row)])

    with open(out / "track_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "frame", "time_s", "coco_class", "x", "y"])
        w.writerows(points)

    totals = Counter(final_class[c["track_id"]] for c in crossings if c["track_id"] in keep)
    print("line crossings by class:", dict(totals))
    print("tracks kept:", len(keep), "of", len(track_frames))
    print("outputs in", out.resolve())


if __name__ == "__main__":
    main()
