"""Draw every track's foot-point path on the reference frame.

I used this to place the leg zones where traffic actually runs instead of
guessing from a single frame.

    python src/plot_tracks.py outputs/track_points.csv data/reference_frame.jpg --zones data/zones_pie_ix.json
"""
import argparse
import csv
import json
from collections import Counter, defaultdict

import cv2
import numpy as np

COCO_COLOURS = {0: (255, 200, 0), 1: (0, 200, 0), 2: (60, 180, 255), 3: (200, 0, 200), 5: (40, 40, 230), 7: (0, 140, 255)}

p = argparse.ArgumentParser()
p.add_argument("points")
p.add_argument("frame")
p.add_argument("--zones", default=None)
p.add_argument("--out", default="outputs/trajectories.jpg")
p.add_argument("--min-points", type=int, default=10)
args = p.parse_args()

img = cv2.imread(args.frame)
h, w = img.shape[:2]
img = (img * 0.55).astype(np.uint8)
tracks = defaultdict(list)
classes = defaultdict(Counter)
with open(args.points) as f:
    for row in csv.DictReader(f):
        tracks[row["track_id"]].append((float(row["x"]), float(row["y"])))
        classes[row["track_id"]][int(row["coco_class"])] += 1

for tid, path in tracks.items():
    if len(path) < args.min_points:
        continue
    cls = classes[tid].most_common(1)[0][0]
    path = np.array(path).astype(np.int32)
    cv2.polylines(img, [path], False, COCO_COLOURS.get(cls, (255, 255, 255)), 2)
    cv2.circle(img, tuple(path[0]), 5, (255, 255, 255), -1)  # start
    cv2.putText(img, str(tid), tuple(path[-1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

if args.zones:
    cfg = json.load(open(args.zones))
    for name, poly in cfg["legs"].items():
        poly = (np.array(poly) * [w, h]).astype(np.int32)
        cv2.polylines(img, [poly], True, (255, 255, 255), 2)
        cx, cy = poly.mean(axis=0).astype(int)
        cv2.putText(img, name, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    for name, line in cfg.get("lines", {}).items():
        a, b = (np.array(line) * [w, h]).astype(int)
        cv2.line(img, tuple(a), tuple(b), (0, 255, 255), 3)
        cv2.putText(img, name, tuple(b), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

cv2.imwrite(args.out, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
print("wrote", args.out)
