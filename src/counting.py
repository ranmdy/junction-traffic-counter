"""Turn tracked foot points into count tables.

Works off track_points.csv (written by count_junction.py), so I can change
zones, lines or the stitching and recount in a second instead of re-running
YOLO for about 6 minutes.

    python src/counting.py outputs/track_points.csv --zones data/zones_pie_ix.json \
        --clock "2017-07-09 14:19:01" --stitch --out outputs
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

COCO_TO_CLASS = {0: "pedestrian", 1: "bicycle", 2: "car", 3: "motorbike", 5: "bus", 7: "truck"}
CLASS_ORDER = ["car", "bus", "truck", "motorbike", "bicycle", "pedestrian"]
# which classes are allowed to be stitched together - car and truck swap labels all the time
CLASS_GROUP = {"car": "light", "truck": "light", "bus": "bus", "motorbike": "two-wheel",
               "bicycle": "two-wheel", "pedestrian": "pedestrian"}


def load_zones(path, width=1920, height=1080):
    cfg = json.loads(Path(path).read_text())
    scale = np.array([width, height], dtype=float)
    legs = {name: (np.array(poly) * scale).astype(np.float32) for name, poly in cfg["legs"].items()}
    lines = {name: (np.array(pts) * scale).astype(float) for name, pts in cfg.get("lines", {}).items()}
    return cfg, legs, lines


def in_polygon(point, poly):
    return cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False) >= 0


def side_of_line(point, line):
    (x1, y1), (x2, y2) = line
    return np.sign((x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1))


def segments_cross(p, q, line):
    a, b = line
    d1, d2 = side_of_line(p, line), side_of_line(q, line)
    d3, d4 = side_of_line(a, (p, q)), side_of_line(b, (p, q))
    return d1 != d2 and d1 != 0 and d2 != 0 and d3 != d4


def movement_type(entry, exit, leg_order):
    # legs listed clockwise seen from above; right-hand traffic (Canada)
    if entry not in leg_order or exit not in leg_order:
        return "unknown"
    step = (leg_order.index(exit) - leg_order.index(entry)) % len(leg_order)
    return {0: "U", 1: "left", 2: "through", 3: "right"}.get(step, "unknown")


def read_points(path):
    tracks = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            tracks[int(r["track_id"])].append((int(r["frame"]), float(r["time_s"]), int(r["coco_class"]),
                                               float(r["x"]), float(r["y"])))
    for pts in tracks.values():
        pts.sort()
    return tracks


def majority_class(pts):
    return COCO_TO_CLASS[Counter(p[2] for p in pts).most_common(1)[0][0]]


def velocity(pts, at_end=True, n=10):
    # px/s from the first or last n points; short fragments just get zero
    seg = pts[-n:] if at_end else pts[:n]
    if len(seg) < 3 or seg[-1][1] == seg[0][1]:
        return np.zeros(2)
    return np.array([seg[-1][3] - seg[0][3], seg[-1][4] - seg[0][4]]) / (seg[-1][1] - seg[0][1])


def stitch(tracks, max_gap=2.0, base_radius=60.0, min_points=3):
    """Join fragments of the same road user.

    When a far-side car goes behind a near-side one the tracker drops it and
    gives it a new ID when it comes back. If track B starts within max_gap
    seconds of track A ending, close to where A was heading, and in the same
    class group, B is taken to be A. Greedy on distance, one link each way.
    """
    ends, starts = {}, {}
    for tid, pts in tracks.items():
        if len(pts) < min_points:
            continue
        cls = CLASS_GROUP[majority_class(pts)]
        ends[tid] = (pts[-1][1], np.array(pts[-1][3:5]), velocity(pts, True), cls)
        starts[tid] = (pts[0][1], np.array(pts[0][3:5]), cls)

    candidates = []
    for a, (ta, pa, va, ca) in ends.items():
        for b, (tb, pb, cb) in starts.items():
            gap = tb - ta
            if a == b or ca != cb or not (0 < gap <= max_gap):
                continue
            predicted = pa + va * gap
            # allow more slack the faster it was going and the longer it was gone
            radius = base_radius + 0.5 * np.linalg.norm(va) * gap
            d = np.linalg.norm(pb - predicted)
            if d <= radius:
                candidates.append((d / radius + 0.2 * gap, a, b))

    successor, predecessor = {}, {}
    for _, a, b in sorted(candidates):
        if a in successor or b in predecessor:
            continue
        successor[a], predecessor[b] = b, a

    merged = {}
    for tid in tracks:
        if tid in predecessor:
            continue
        chain, pts = [tid], list(tracks[tid])
        while chain[-1] in successor:
            nxt = successor[chain[-1]]
            chain.append(nxt)
            pts += tracks[nxt]
        merged[tid] = (sorted(pts), chain)
    return merged


def zone_path(pts, legs, min_outside=30):
    # legs visited in order. The same leg only counts twice if the track spent a
    # second or more outside every zone in between - that's how a U-turn shows up
    # without every car that sits on a zone edge becoming one.
    path, outside = [], 0
    for p in pts:
        here = next((name for name, poly in legs.items() if in_polygon(p[3:5], poly)), None)
        if here is None:
            outside += 1
            continue
        if not path or here != path[-1] or outside >= min_outside:
            path.append(here)
        outside = 0
    return path


def infer_exit(pts, legs, entry, horizon=2.0, min_speed=40.0):
    # Far-side cars often vanish behind near-side traffic before they reach their
    # exit leg. If the track was moving, run its last velocity forward for up to
    # `horizon` seconds and take the first other leg it lands in. Flagged in the
    # output so it can be reported apart from observed exits.
    v = velocity(pts, at_end=True, n=15)
    if np.linalg.norm(v) < min_speed:
        return ""
    end = np.array(pts[-1][3:5])
    for step in np.arange(0.1, horizon + 1e-9, 0.1):
        q = end + v * step
        here = next((name for name, poly in legs.items() if in_polygon(q, poly)), None)
        if here and here != entry:
            return here
    return ""


def line_crossings(pts, lines, cfg):
    # net crossing per line - a box jittering on a line flips side over and over
    out = []
    for lname, line in lines.items():
        events = []
        for p, q in zip(pts, pts[1:]):
            if segments_cross(p[3:5], q[3:5], line):
                events.append((side_of_line(q[3:5], line), q[1], q[0]))
        if events and len(events) % 2 == 1:
            side, t, frame = events[-1]
            direction = cfg["line_directions"][lname]["positive" if side > 0 else "negative"]
            out.append({"line": lname, "direction": direction, "time_s": round(t, 2), "frame": frame})
    return out


def count_all(points_csv, zones_json, out_dir, clock=None, bin_minutes=15, min_frames=5,
              do_stitch=False, max_gap=2.0, do_infer=False, width=1920, height=1080):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg, legs, lines = load_zones(zones_json, width, height)
    leg_order = cfg.get("leg_order", list(legs))
    clock0 = datetime.fromisoformat(clock) if clock else None

    raw = read_points(points_csv)
    if do_stitch:
        merged = stitch(raw, max_gap=max_gap)
    else:
        merged = {tid: (pts, [tid]) for tid, pts in raw.items()}

    movements, crossings = [], []
    for tid, (pts, chain) in sorted(merged.items()):
        if len(pts) < min_frames:
            continue
        cls = majority_class(pts)
        path = zone_path(pts, legs)
        entry = path[0] if path else ""
        exit = path[-1] if len(path) > 1 else ""
        inferred = ""
        if do_infer and entry and not exit:
            exit = infer_exit(pts, legs, entry)
            inferred = "yes" if exit else ""
        movements.append({"track_id": tid, "class": cls, "entry": entry, "exit": exit, "exit_inferred": inferred,
                          "movement": movement_type(entry, exit, leg_order) if exit else "",
                          "path": ">".join(path), "t_first_s": round(pts[0][1], 2),
                          "t_last_s": round(pts[-1][1], 2), "frames": len(pts),
                          "joined_ids": " ".join(map(str, chain)) if len(chain) > 1 else ""})
        for c in line_crossings(pts, lines, cfg):
            crossings.append({"track_id": tid, "class": cls, **c})
    crossings.sort(key=lambda c: c["time_s"])

    def stamp(seconds):
        return (clock0 + timedelta(seconds=seconds)).isoformat(sep=" ") if clock0 else ""

    with open(out / "crossings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["track_id", "class", "line", "direction", "time_s", "clock", "frame"])
        w.writeheader()
        for c in crossings:
            w.writerow({**c, "clock": stamp(c["time_s"])})

    with open(out / "tracks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["track_id", "class", "entry", "exit", "exit_inferred", "movement", "path",
                               "t_first_s", "t_last_s", "frames", "joined_ids"])
        w.writeheader()
        w.writerows(movements)

    # 15-minute bins aligned to the clock (14:15, 14:30 ...) the way a count sheet is,
    # not to whenever the camera happened to start
    bin_s = bin_minutes * 60
    offset = (clock0.minute * 60 + clock0.second) % bin_s if clock0 else 0
    sheet = defaultdict(Counter)
    for c in crossings:
        b = int((c["time_s"] + offset) // bin_s)
        sheet[(b, c["line"], c["direction"])][c["class"]] += 1
    with open(out / "counts_15min.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bin_start", "line", "direction"] + CLASS_ORDER + ["total_vehicles"])
        for (b, lname, direction), cnt in sorted(sheet.items()):
            if clock0:
                label = (clock0 - timedelta(seconds=offset) + timedelta(seconds=b * bin_s)).strftime("%H:%M")
            else:
                label = f"{b * bin_minutes} min"
            vehicles = sum(cnt[k] for k in CLASS_ORDER if k != "pedestrian")
            w.writerow([label, lname, direction] + [cnt[k] for k in CLASS_ORDER] + [vehicles])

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

    print("line crossings by class:", dict(Counter(c["class"] for c in crossings)))
    print("completed movements:", sum(1 for m in movements if m["movement"]),
          "| exits inferred:", sum(1 for m in movements if m["exit_inferred"]),
          "| tracks:", len(movements), "| joined by stitching:", sum(1 for m in movements if m["joined_ids"]))
    return movements, crossings


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("points")
    p.add_argument("--zones", required=True)
    p.add_argument("--out", default="outputs")
    p.add_argument("--clock", default=None)
    p.add_argument("--bin-minutes", type=int, default=15)
    p.add_argument("--min-frames", type=int, default=5)
    p.add_argument("--stitch", action="store_true")
    p.add_argument("--max-gap", type=float, default=2.0)
    p.add_argument("--infer-exit", action="store_true")
    p.add_argument("--size", default="1920x1080", help="frame size the points are in")
    a = p.parse_args()
    w, h = map(int, a.size.split("x"))
    count_all(a.points, a.zones, a.out, a.clock, a.bin_minutes, a.min_frames, a.stitch, a.max_gap, a.infer_exit, w, h)
