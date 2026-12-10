"""Count vehicles and pedestrians at a junction from video.

YOLO26 detection + ByteTrack/BoT-SORT through Ultralytics. Each track's
bottom-centre point (mapped back to a reference frame if the camera moves)
is saved to track_points.csv, then counting.py turns those points into line
crossings by direction, a turning movement per object, the 15-min sheet and
the turning-movement table.

    python src/count_junction.py data/raw/pie-ix-sherbrooke.webm --zones data/zones_pie_ix.json \
        --device mps --stabilise --ref-time 20 --clock "2017-07-09 14:19:01" --stitch
"""
import argparse
import csv
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from counting import COCO_TO_CLASS, CLASS_ORDER, count_all, load_zones, segments_cross, side_of_line

COLOURS = {"car": (60, 180, 255), "bus": (40, 40, 230), "truck": (0, 140, 255),
           "motorbike": (200, 0, 200), "bicycle": (0, 200, 0), "pedestrian": (255, 200, 0)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--zones", required=True, help="json with leg zones and count lines")
    p.add_argument("--model", default="weights/yolo26s.pt")
    p.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml, botsort.yaml or a yaml path")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None, help="mps, cpu, 0 ... (ultralytics falls back to cpu on a Mac)")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--clock", default=None, help="wall-clock time of frame 0, e.g. '2017-07-09 14:19:01'")
    p.add_argument("--bin-minutes", type=int, default=15)
    p.add_argument("--min-frames", type=int, default=5, help="drop tracks shorter than this")
    p.add_argument("--stitch", action="store_true", help="join track fragments broken by occlusion")
    p.add_argument("--infer-exit", action="store_true", help="extrapolate exits of tracks lost mid-junction")
    p.add_argument("--out", default="outputs")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--stabilise", action="store_true",
                   help="map points back to a reference frame (handheld footage)")
    p.add_argument("--ref-time", type=float, default=0.0,
                   help="time (s) of the frame the zones were drawn on")
    return p.parse_args()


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

    model = YOLO(args.model)
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    cam = CameraMotion(read_frame(args.video, int(args.ref_time * fps))) if args.stabilise else None
    track_classes = defaultdict(Counter)
    last_point = {}
    line_flips = defaultdict(int)   # only for the on-screen counter, the real count is in counting.py
    points = []

    stream = model.track(args.video, stream=True, persist=True, tracker=args.tracker, conf=args.conf,
                         imgsz=args.imgsz, classes=list(COCO_TO_CLASS), device=args.device, verbose=False)
    for frame_no, result in enumerate(stream):
        t = frame_no / fps
        frame = result.orig_img
        if frame_no % 300 == 0:
            print(f"  {t:5.1f} s done, {len(track_classes)} tracks so far", flush=True)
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
                track_classes[tid][COCO_TO_CLASS[c]] += 1
                point = feet[k]
                points.append((tid, frame_no, round(t, 3), c, round(float(point[0]), 1), round(float(point[1]), 1)))
                if tid in last_point:
                    for lname, line in lines.items():
                        if segments_cross(last_point[tid], point, line):
                            line_flips[(tid, lname)] += 1
                last_point[tid] = point
                live.append((tid, track_classes[tid].most_common(1)[0][0], boxes[k]))

        if writer:
            # odd number of flips = on the far side of the line = one net crossing
            seen = Counter(track_classes[tid].most_common(1)[0][0]
                           for (tid, _), n in line_flips.items() if n % 2 == 1)
            text = [f"t = {t:5.1f} s   line crossings"] + [f"{k}: {seen[k]}" for k in CLASS_ORDER if seen[k]]
            writer.write(draw(frame, legs, lines, cam, live, text))

    if writer:
        writer.release()

    with open(out / "track_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "frame", "time_s", "coco_class", "x", "y"])
        w.writerows(points)

    count_all(out / "track_points.csv", args.zones, out, clock=args.clock, bin_minutes=args.bin_minutes,
              min_frames=args.min_frames, do_stitch=args.stitch, do_infer=args.infer_exit,
              width=width, height=height)
    print("outputs in", out.resolve())


if __name__ == "__main__":
    main()
