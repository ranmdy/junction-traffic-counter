# Junction traffic counter

Counting cars, buses, trucks, motorbikes, bikes and pedestrians at a signalised junction from video, with YOLO26 for detection and ByteTrack for tracking. The output is what you'd get from someone standing on the corner with a clicker board: counts per class and direction in 15-minute bins, and a turning-movement table (which approach each vehicle came in on and which leg it left by).

I wanted to see how close an off-the-shelf detector and tracker get to a manual turning-movement count, and where they fall apart, before trusting one on anything that matters. Manual TMCs are still where most signal timing and intersection capacity work starts (the ITE Manual of Transportation Engineering Studies sets out how they're taken, in 15-minute intervals by movement), and they're expensive to collect. A tool that does it from video is only useful if you know its error per class and per movement, so most of the time here went into the validation and the failure cases, not the pipeline.

![annotated clip, 39-45 s](outputs/figures/clip_39-45s.gif)

## Data

The footage is "Intersection Pie-IX-Sherbrooke.webm" from Wikimedia Commons, by User:Thomas1313, licensed CC BY-SA 4.0 (https://commons.wikimedia.org/wiki/File:Intersection_Pie-IX-Sherbrooke.webm). It's 60.6 s of 1080p at 29.97 fps, shot on 9 July 2017 around 14:19 (from the file metadata) at boulevard Pie-IX and rue Sherbrooke in Montreal. It's in the repo at `data/raw/`, and any derived video or stills keep the same CC BY-SA 4.0 licence and credit.

It isn't ideal count footage. It's what I could find under an open licence, and it makes a harder test than a mast camera would. The camera is handheld at street level on one corner, not on a mast. It pans about 450 px in the first 15 s, and the far side of the junction is regularly hidden behind near-side traffic. If I can get sensible numbers out of this, a fixed camera on a pole should be easier.

As a sanity check on how busy the junction is, I also pulled the City of Montreal's own turning-movement count for Pie-IX / Sherbrooke (21 Feb 2017, 15-min bins) from their open data portal, "Comptages des véhicules, cyclistes et piétons aux intersections munies de feux de circulation", CC BY 4.0, https://donnees.montreal.ca/dataset/comptage-vehicules-pietons. That extract is in `data/montreal_count_pie-ix_sherbrooke_2017-02-21.csv`. It's a different day and season, so it's context, not ground truth for the clip. Full source notes are in `data/SOURCE.md`.

## How it works

1. **Detection.** YOLO26s (Ultralytics 8.4.232, stock COCO weights) at imgsz 1280, keeping person, bicycle, car, motorcycle, bus and truck. A person box sitting on a bicycle or motorbike box is dropped, so a cyclist isn't also counted as a pedestrian.
2. **Tracking.** ByteTrack through `model.track(persist=True)`. I also tried BoT-SORT with ReID and a longer buffer (see validation). It didn't help here.
3. **Camera motion.** Because the camera moves, every frame is matched to a reference frame (the one at 20 s that the zones are drawn on) with ORB features from the top half of the image (buildings, poles, trees), and a RANSAC homography. Each track's bottom-centre point is mapped into reference coordinates before any zone or line test. That way the zones stay on the road while the picture moves.
4. **Counting** (`src/counting.py`, which works off the saved track points so I can recount without re-running YOLO):
   - Count lines give crossings by direction. Each track counts once per line, by net crossing (where it ends up compared with where it started). Without that, a box jittering on a line counts over and over. The articulated bus did exactly that when it filled the frame.
   - Leg zones give the turning movement: first leg zone visited = approach, last = exit. Left/through/right/U comes from the order of the legs clockwise and right-hand traffic.
   - Optional stitching joins a track that ends mid-junction to one that starts within 2 s near where the first was heading, in the same class group (car and truck count as one group, since YOLO swaps those labels all the time).
   - Class per track is the majority vote over its frames.
   - 15-minute bins are aligned to the clock (14:15, 14:30 ...) the way a count sheet is, not to the start of the video.

The zones and lines are in `data/zones_pie_ix.json`, as fractions of the frame. I placed them by first running the tracker with no zones and plotting every stabilised track on the reference frame (`src/plot_tracks.py`), then drawing the zones where the traffic actually runs:

![trajectories and zones](outputs/figures/trajectories.jpg)

### Which leg is which

The 139 bus, signed "Pie-IX", comes straight down the far-left approach and leaves bottom-right, so I take that diagonal to be Pie-IX and the far road with the cones to be Sherbrooke. With the camera on the NE corner looking SW, that makes far-left = S (Pie-IX south), far-right = W (Sherbrooke west), bottom-right = N (Pie-IX north) and bottom-left = E (Sherbrooke east). **The compass names are my inference, not something I confirmed on site.** The left/through/right types only depend on the order of the legs around the junction, so they hold even if the names are off. There is one thing that doesn't fit, though, and it's covered under Limitations.

## Running it

```
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -r requirements.txt
```

Weights download on first use. I keep them in `weights/` (git-ignored). Then, from the project folder:

```
.venv/bin/python src/count_junction.py data/raw/pie-ix-sherbrooke.webm --zones data/zones_pie_ix.json \
    --model weights/yolo26s.pt --device mps --stabilise --ref-time 20 \
    --clock "2017-07-09 14:19:01" --stitch --out outputs
```

`--device mps` matters on a Mac. Without it ultralytics 8.4 runs on the CPU, which is about 6x slower here (0.64 vs 0.10 s per frame). A full pass over the 60 s clip, writing the annotated video, takes about 6 minutes (358 s) on an M5. Two runs with the same settings gave identical tracks, so the numbers below are repeatable. Drop `--stabilise` for a fixed camera.

That writes to `outputs/`:

- `annotated.mp4`: boxes, IDs, the zones warped into each frame, and a running line count (git-ignored because of size; stills are in `outputs/figures/`)
- `track_points.csv`: every tracked foot point in reference coordinates, the input to everything below
- `crossings.csv`: one row per line crossing, with class, direction and clock time
- `tracks.csv`: one row per (stitched) track, with approach, exit, movement type and the IDs that were joined
- `counts_15min.csv`: the count sheet, one row per 15-min bin x line x direction, columns per class
- `turning_movements.csv`: approach x class with left / through / right / U

To recount with different zones or settings without re-running detection:

```
.venv/bin/python src/counting.py outputs/track_points.csv --zones data/zones_pie_ix.json \
    --clock "2017-07-09 14:19:01" --stitch --out outputs
.venv/bin/python src/validate.py --tracks outputs/tracks.csv --start 20 --end 61
```

## Validation

### How I made the hand count

I counted the last 41 s of the clip (20 s to the end, 60.6 s), the part after the camera stops panning. I stepped through it at 2-4 frames a second using timestamped contact sheets and zoomed crops of the far side, and wrote down every vehicle that made a complete movement: which leg it came in on, which leg it left by, its class and the time it left. That's `data/validation/manual_count.csv`, 27 movements. I gave each one a confidence. 19 are high, 5 medium and 3 low. The medium and low ones are nearly all right turns from W to S on the far side, where cars pass behind the near-side platoon and I'm partly inferring that a car that went in came out. So my own count of that movement could be out by one or two. I also counted crossings of the three road count lines in the same window (`data/validation/manual_lines.csv`). Those are easier to be sure of, because each line sits where a vehicle is in clear view.

I didn't hand count pedestrians one by one. There's a group of people waiting at the bus stop on the left who walk in and out of each other, and I couldn't keep IDs on them by eye either. For pedestrians I only report how many track IDs the tool used, as a sign of how badly it fragments.

`src/validate.py` matches tool tracks to the window by the time they leave the last zone, and compares totals. It doesn't pair individual vehicles, so a miss and a false hit on the same movement would cancel out. The per-movement table below shows where that could be hiding.

### Final set-up (YOLO26s, ByteTrack, stitching on)

Completed movements, 20-61 s:

| Class | Hand count | Tool | Error |
|---|---|---|---|
| Car (car + truck) | 24 | 15 | -9 (-38%) |
| Bus | 2 | 2 | 0 |
| Bicycle | 1 | 1 | 0 |
| All | 27 | 18 | -9 (-33%) |

No motorbikes or trucks went through in the window by my count. YOLO labelled the articulated bus "truck" for about 20 frames, and a few cars too, but the majority vote put every completed track back in the right class.

By movement:

| Movement | Type | Hand count | Tool |
|---|---|---|---|
| S -> N | through | 8 | 7 |
| W -> S | right | 15 | 6 |
| W -> N | left | 2 | 2 |
| W -> W | U-turn | 1 | 0 |
| S -> E | right (bicycle) | 1 | 1 |
| N -> W | | 0 | 1 |
| S -> S | | 0 | 1 |

Sum of absolute errors over movements: 13 on 27.

Nearly all of the shortfall is one movement. Of the 15 W -> S right turns, the tool completes 6. Looking at when they happen: of the 11 that leave before about 53 s, it gets 2. Of the 4 that leave after 54 s, it gets all 4. Between 35 and 48 s a platoon of S -> N cars runs across the near side and hides the far-side right turners, so their tracks break up and never reach the exit zone. Once the near side is clear, the tool is fine.

![41 s: near-side car in front of the far-side right turners](outputs/figures/annotated_41s.jpg)

At 41 s, above, the S -> N car in the middle hides the far side, where the W -> S right turners are queued. At 54 s, below, the near side is empty, and the second articulated bus and the cars behind it make the same right turn in clear view. The tool gets all of those.

![54 s: near side clear](outputs/figures/annotated_54s.jpg)

The S -> S and N -> W are false. The N -> W is a 10-frame fragment at 47-48 s. The S -> S is a car track stitched from three pieces (IDs 989, 1126, 1271) that starts and ends in the S zone, which looks like a wrong join. I think it's an S -> N car whose exit piece got lost, with another piece attached instead. That's also where one of the missing S -> N cars probably went.

Count lines, same window:

| Line, direction | Class | Hand count | Tool |
|---|---|---|---|
| Pie-IX north, out (NB) | car | 9 | 9 |
| Pie-IX north, out (NB) | bus | 1 | 1 |
| Pie-IX south, in (NB) | car | 7 | 7 |
| Pie-IX south, in (NB) | bus | 1 | 1 |
| Sherbrooke west, in (EB) | car | 15 | 14 |
| Sherbrooke west, in (EB) | bus | 1 | 0 |
| Sherbrooke west, out (WB) | car | 1 | 2 |

The line counts are much better than the movement counts: 33 of 35 vehicles, off by one in three cells. A line only needs a track to survive a few frames either side of it, while a movement needs one track, or stitched pieces of one, to get all the way across the junction. The missed bus is the second articulated bus, which comes in at the very right edge of the frame. Its box is clipped by the edge, and its foot point never gets past the line. The extra WB car is track 1371 at 49.0 s. It isn't in my count, and I haven't pinned down what it is.

For the full 60.6 s clip, the count sheet (`outputs/counts_15min.csv`) has a single partial bin, 14:15-14:30, since the clip starts at 14:19:01. It's laid out the way a count board would be: one row per line and direction, one column per class.

### Other set-ups I tried

All on the same clip and window, recounted from saved track points with `src/counting.py`:

| Detector | Tracker | Stitching | Exit inference | Completed (of 27) | All-class error | W -> S found (of 15) | Sum abs. error |
|---|---|---|---|---|---|---|---|
| YOLO26s | ByteTrack | no | no | 13 | -52% | 4 | 16 |
| YOLO26s | ByteTrack | yes | no | 18 | -33% | 6 | 13 |
| YOLO26s | ByteTrack | yes | yes | 19 | -30% | 7 | 12 |
| YOLO26s | BoT-SORT + ReID | no | no | 13 | -52% | 4 | 16 |
| YOLO26s | BoT-SORT + ReID | yes | no | 17 | -37% | 6 | 12 |
| YOLO26s | BoT-SORT + ReID | yes | yes | 18 | -33% | 7 | 11 |
| YOLO26m | ByteTrack | yes | no | 16 | -41% | 4 | 17 |

What I take from that:

- Stitching broken tracks is what helps most, more than the choice of tracker. It took ByteTrack from 13 to 18 completed movements.
- BoT-SORT with ReID and a 90-frame buffer didn't hold IDs through the occlusion any better than ByteTrack here. It got the Sherbrooke line closer (15 or 16 against 15, ByteTrack 14) and the movement sum a little lower, but its completed total is no better. My guess is that the ReID features don't have much to work with on a car seen side-on at 60 px tall, but I haven't tested that.
- Exit inference (carry a track that disappears mid-junction forward on its last velocity for up to 2 s, and give it the exit zone it lands in) buys one more right turn. I left it off in the final set-up because it's a guess. With it on, `tracks.csv` marks those exits in an `exit_inferred` column, so they can be checked.
- YOLO26m was slightly worse than YOLO26s on this clip. The bigger model didn't find more of the occluded cars, which fits with the problem being tracking through occlusion, not detection.
- Nothing I tried gets most of the far-side right turns between 35 and 48 s. I'd rather report that than tune zones on this same clip until the number matches. I came close to widening the S exit zone, and stopped, because it would have been fitting the validation set.

Pedestrians: the tool used 35 track IDs for pedestrians that were last seen in the window, with stitching on (48 without). The number of people actually walking through is far lower than that. Most of the bus-stop group are standing still. So pedestrian totals from this tool would be badly inflated, and I wouldn't use them without a proper hand count and a better crossing line.

## Limitations and known failure cases

- **Occlusion on the far side.** This is the big one, see above. When near-side traffic passes in front, far-side tracks break, and stitching only joins the pieces if the gap is under 2 s. A camera higher up, on a mast or a building, would fix most of this. On a street-level camera, expect right and left turns on the far approaches to be undercounted when the near side is busy.
- **ID switches and fragmentation.** Stitching joins fragments of the same vehicle, but it can also join two different cars if one disappears just where another appears. Car and truck are treated as one group for that reason. There's at least one wrong join in the validation window (the S -> S above), and I only looked at the completed movements, not all 51 joins.
- **Pedestrians aren't validated.** See above. The per-person counts aren't trustworthy, especially for groups standing still.
- **No night, rain or snow.** This is one sunny afternoon in July. I'd expect detection to drop at night (headlight glare, small dark pedestrians), and in snow in Montreal. I haven't tested it, because I don't have open footage of the same junction in those conditions.
- **Handheld camera.** The stabilisation works on the background, but during the big pan (3-15 s) part of the junction is out of view, so anything that passes then is missed or half-tracked. That's why the hand count starts at 20 s.
- **Objects clipped by the frame edge.** The articulated bus entering on the right edge never got its foot point across the count line. Any vehicle that enters or leaves through the edge of the frame instead of through a zone won't get a movement.
- **One partial 15-minute bin.** The binning works, but a 60 s clip can't show more than one partial interval. A real TMC needs at least an hour or two of footage, and I'd want to validate on several of those bins, not 41 s.
- **The zones were drawn on the same clip they were validated on.** I placed them from the tracks in this video, before looking at the error numbers. I didn't move them afterwards, except to fix a line that was cutting through the bus-stop group (logged in `notes/errors.md`). That's still not independent validation. The next step would be to draw the zones on one stretch of footage and count another.
- **Compass directions are inferred.** I worked them out from the bus route signs and the street layout, not on site. One thing argues against my mapping. The city's own count for this junction (February 2017, 12:00-13:00) has only 82 eastbound right turns an hour, about 1.4 a minute, but I hand counted 15 W -> S right turns in 41 s. Either my leg names are wrong, or the traffic that day was diverted. The far side is full of construction cones in July 2017, which makes the second one plausible, but I can't confirm it from the clip. The left/through/right types don't depend on the names.
- **Stock COCO weights.** No fine-tuning. COCO doesn't know the difference between a city bus and a coach, or a pickup and a car, so the classes are COCO's, not an FHWA 13-class scheme. That's fine for a basic TMC, but not for heavy-vehicle percentages.

## Files

```
data/raw/                 the clip (CC BY-SA 4.0, see data/SOURCE.md)
data/zones_pie_ix.json    leg zones, count lines, line directions
data/validation/          my hand counts: movements and line crossings, 20 s to the end
data/reference_frame.jpg  the frame at 20 s the zones are drawn on
src/count_junction.py     video -> tracked points -> counts (calls counting.py)
src/counting.py           points + zones -> crossings, movements, 15-min sheet, TMC
src/validate.py           tool vs hand count
src/plot_tracks.py        draws tracks and zones on the reference frame
src/trackers/             the BoT-SORT config I tried
data/montreal_count_*.csv the city's count for this junction (context only, see Data)
data/zones_empty.json     no zones, used for the first trajectory plot
weights/                  YOLO weights, downloaded on first run, not in git
outputs/                  results of the final run, plus exp_* folders for the other set-ups
                          (those were recounted without --clock, so their sheets say "0 min"
                          instead of 14:15; the counts are the same)
notes/errors.md           everything that broke along the way
```

## Status and next steps

Finished: the video-to-counts script, the 15-minute count sheet and turning-movement table, the stabilisation for a handheld camera, and a hand-counted validation of 41 s of the clip with the error per class and per movement. Everything in `outputs/` comes from one command, and rerunning it gives the same tracks.

Open: cars are undercounted by 38% in the turning movements (all classes together, 33%), almost all of it far-side right turns that are hidden behind near-side traffic and lose their tracks. Count lines on the same clip are much closer (33 of 35). Pedestrians aren't validated. The one wrong stitching join (S -> S, track 989) is still in the results. All of this is in `notes/errors.md` with what I tried.

What I think would help, in the order I'd try it:

- Footage from a fixed camera up on a mast or a building. Most of the loss is a street-level camera looking across a platoon, so a higher view should do more than any tracker setting.
- A longer clip, an hour or more, so there are real 15-minute bins to compare with a manual count. 41 s only tests the pipeline, not the counts you'd put on a count sheet.
- Draw the zones on one stretch of footage and validate on another, so the zones aren't fitted to the same traffic they're tested on.
- A stricter stitching rule (heading check, smaller radius) and a proper check of every join, not just the ones that finish a movement.
- A hand count of pedestrians, and a crossing line placed away from where people queue.

## Licence

The code is MIT, see LICENSE. The junction video in `data/raw/` isn't covered by that: it keeps its own CC BY-SA 4.0 licence (Thomas1313, Wikimedia Commons), and so do the annotated stills and any video made from it.

## References

- Ultralytics YOLO26 and the tracking mode docs: https://docs.ultralytics.com/models/yolo26/ and https://docs.ultralytics.com/modes/track/
- Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W. and Wang, X. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. ECCV 2022. arXiv:2110.06864
- Aharon, N., Orfaig, R. and Bobrovsky, B.-Z. (2022). BoT-SORT: Robust Associations Multi-Pedestrian Tracking. arXiv:2206.14651
- Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. ECCV 2014. arXiv:1405.0312 (the classes the stock weights know)
- Rublee, E., Rabaud, V., Konolige, K. and Bradski, G. (2011). ORB: An efficient alternative to SIFT or SURF. ICCV 2011 (the features used for stabilisation)
- FHWA (2022). Traffic Monitoring Guide. U.S. Department of Transportation, Federal Highway Administration. https://www.fhwa.dot.gov/policyinformation/tmguide/tmg_2022/ (background on vehicle classes and non-motorised counts)
- Schroeder, B., Cunningham, C., Findley, D., Hummer, J. and Foyle, R. (2010). Manual of Transportation Engineering Studies, 2nd ed. Institute of Transportation Engineers, Washington, D.C. The volume studies chapter is where the 15-min-by-movement layout comes from
- City of Montreal open data: Comptages des véhicules, cyclistes et piétons aux intersections munies de feux de circulation, CC BY 4.0
- Wikimedia Commons: Intersection Pie-IX-Sherbrooke.webm, Thomas1313, CC BY-SA 4.0
