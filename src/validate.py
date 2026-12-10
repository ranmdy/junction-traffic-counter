"""Compare my hand count with the tool's count over the same stretch of video.

The hand count (data/validation/manual_count.csv) has one row per road user
that completed a movement in the window, with the time it left the junction.
The tool side comes from tracks.csv. A track is matched to the window by
its last-seen time, the same rule I used when counting by hand.

    python src/validate.py --tracks outputs/tracks.csv --manual data/validation/manual_count.csv --start 20 --end 50
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

CLASSES = ["car", "bus", "truck", "motorbike", "bicycle", "pedestrian"]

p = argparse.ArgumentParser()
p.add_argument("--tracks", default="outputs/tracks.csv")
p.add_argument("--manual", default="data/validation/manual_count.csv")
p.add_argument("--start", type=float, required=True)
p.add_argument("--end", type=float, required=True)
p.add_argument("--manual-lines", default="data/validation/manual_lines.csv")
p.add_argument("--crossings", default=None, help="crossings.csv, defaults to next to --tracks")
p.add_argument("--out", default="outputs/validation.csv")
args = p.parse_args()

manual = list(csv.DictReader(open(args.manual)))
all_tracks = list(csv.DictReader(open(args.tracks)))
tool = [r for r in all_tracks
        if r["exit"] and args.start <= float(r["t_last_s"]) < args.end and r["class"] != "pedestrian"]
# pedestrians aren't in the movement hand count (see README), so they're only summarised here
peds = [r for r in all_tracks if r["class"] == "pedestrian" and args.start <= float(r["t_last_s"]) < args.end]

# pickups and vans get called truck by COCO weights about as often as car,
# and in a count sheet they are all light vehicles anyway
def light(cls):
    return "car" if cls == "truck" else cls

def movement_key(r):
    return (r["entry"], r["exit"])

manual_by_class = Counter(r["class"] for r in manual)
tool_by_class = Counter(r["class"] for r in tool)

rows = []
print(f"window {args.start:.0f}-{args.end:.0f} s")
print(f"{'class':<12}{'manual':>8}{'tool':>8}{'error':>8}{'% error':>10}")
for cls in CLASSES:
    m, t = manual_by_class[cls], tool_by_class[cls]
    if m == 0 and t == 0:
        continue
    pct = f"{100 * (t - m) / m:.0f}" if m else "n/a"
    print(f"{cls:<12}{m:>8}{t:>8}{t - m:>+8}{pct:>10}")
    rows.append(["class", cls, m, t, t - m, pct])

m_all, t_all = len(manual), len(tool)
print(f"{'all':<12}{m_all:>8}{t_all:>8}{t_all - m_all:>+8}{100 * (t_all - m_all) / max(m_all, 1):>10.0f}")
rows.append(["class", "all", m_all, t_all, t_all - m_all, f"{100 * (t_all - m_all) / max(m_all, 1):.0f}"])

# same thing with car/truck lumped together, since that's where most of the class confusion sits
m_light = Counter(light(r["class"]) for r in manual)
t_light = Counter(light(r["class"]) for r in tool)
print("\ncar + truck together:", m_light["car"], "manual,", t_light["car"], "tool")
rows.append(["class", "car+truck", m_light["car"], t_light["car"], t_light["car"] - m_light["car"],
             f"{100 * (t_light['car'] - m_light['car']) / max(m_light['car'], 1):.0f}"])

print("\nmovements (any class)")
m_mov = Counter(movement_key(r) for r in manual)
t_mov = Counter(movement_key(r) for r in tool)
for key in sorted(set(m_mov) | set(t_mov)):
    m, t = m_mov[key], t_mov[key]
    print(f"  {key[0]:>8} -> {key[1]:<8}{m:>5}{t:>5}{t - m:>+5}")
    rows.append(["movement", f"{key[0]}->{key[1]}", m, t, t - m, f"{100 * (t - m) / m:.0f}" if m else "n/a"])

# absolute movement error is the honest number: +1 on one movement and -1 on
# another cancel in the totals but are still two mistakes on the sheet
abs_err = sum(abs(t_mov[k] - m_mov[k]) for k in set(m_mov) | set(t_mov))
print(f"\nsum of |error| over movements: {abs_err} on {m_all} hand-counted movements")
rows.append(["movement", "sum_abs_error", m_all, t_all, abs_err, f"{100 * abs_err / max(m_all, 1):.0f}"])

print(f"\npedestrian track IDs last seen in the window: {len(peds)} "
      f"({sum(1 for r in peds if r['exit'])} of them with an entry and exit leg)")
rows.append(["pedestrian", "track_ids_in_window", "", len(peds), "", ""])

# count lines - these feed the 15-min sheet, so they get their own check
crossings_path = args.crossings or str(Path(args.tracks).with_name("crossings.csv"))
if Path(args.manual_lines).exists() and Path(crossings_path).exists():
    tool_lines = Counter((r["line"], r["direction"], light(r["class"])) for r in csv.DictReader(open(crossings_path))
                         if args.start <= float(r["time_s"]) < args.end)
    print("\ncount lines (car and truck together)")
    for r in csv.DictReader(open(args.manual_lines)):
        m = int(r["count"])
        t = tool_lines[(r["line"], r["direction"], r["class"])]
        pct = f"{100 * (t - m) / m:.0f}" if m else "n/a"
        print(f"  {r['line']:<16} {r['direction']:<22} {r['class']:<6}{m:>5}{t:>5}{t - m:>+5}{pct:>6}")
        rows.append(["line", f"{r['line']} {r['direction']} {r['class']}", m, t, t - m, pct])

with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["level", "item", "manual", "tool", "error", "pct_error"])
    w.writerows(rows)
print("wrote", args.out)
