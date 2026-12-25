# Errors and dev diary

2026-12-09 — ultralytics install very slow
Set up a uv venv on Python 3.12 (system python3 is 3.14, and I didn't want to bet on torch wheels for it) and ran `uv pip install ultralytics lap`. It hadn't finished after 10 minutes. Probably the torch download, and a few other projects were installing packages on this machine at the same time. That background job got killed when my session ended, so the next day I just reran the same uv command and it finished in a few minutes. FIXED 2026-12-10: ultralytics 8.4.232, torch 2.15.0, MPS available on the M5. YOLO26 exists in this version. `yolo26n.pt`, `yolo26s.pt` and `yolo26m.pt` all downloaded from the ultralytics assets release v8.4.0 and loaded with the 80 COCO classes, so I didn't need to fall back to an older YOLO.

2026-12-09 — disk nearly full
`df` shows 93% used, about 34 GB free. That's fine for one 82 MB clip and the nano/small weights, but I shouldn't keep a lot of annotated video renders around. Weights and annotated video stay out of git. (Update 2026-12-10: the clip itself did end up committed, about 78 MB, because I wanted the repo to run as cloned. The renders are still ignored.)

2026-12-09 — footage only 60 s long
The open-licence clip I'm using (Pie-IX / Sherbrooke, Montreal, see data/SOURCE.md) runs only 60.6 s. A 15-minute bin sheet will have a single partial bin. The binning is written and aligned to clock time, so it will work on real-length footage, but on this clip it can only ever show one partial bin (14:15-14:30). Showing more than one bin needs a longer recording. OPEN.

2026-12-09 — camera view only shows part of the junction
Looking at the frames, the camera is at street level on one corner. It sees the far approach and the cross traffic well, but the near legs are mostly off-screen. Turning movements can only be worked out for the approaches that are actually visible, so the zones have to be drawn to match. Noting it now so I don't claim a full four-leg TMC later.

2026-12-10 — OpenCV reads the clip as 30000 fps
`cv2.CAP_PROP_FPS` returned 30000.0 and the frame count came back as 1,817,910. ffprobe says r_frame_rate is 30000/1001 (29.97 fps), and reading the file through gives 1816 frames, which matches 60.6 s. So OpenCV is reading the numerator of the WebM timebase as the frame rate. If I'd trusted it, every timestamp and every 15-min bin would have been off by a factor of 1000. FIXED: `video_fps()` asks ffprobe first and only falls back to OpenCV if that fails. Seeking by frame number is also unreliable on this file, so the reference frame is found by reading forward.

2026-12-10 — camera is handheld, not fixed
I matched ORB features in the top half of each frame against the frame at 20 s. The camera pans about 450 px sideways between 3 s and 15 s (the pole you see in the early frames), drifts 10-60 px for the rest of the clip, and creeps down about 60 px in the last ten seconds. Zones fixed in pixels would slide around under the traffic. FIXED: `--stabilise` estimates a homography from each frame back to the reference frame (RANSAC on ORB matches, top half only, since the road is full of moving cars) and does all the zone and line tests in reference coordinates. During the big pan part of the junction is simply out of view, and nothing fixes that.

2026-12-10 — first tracking run died with exit code 144 and no output
I ran the first full pass in the foreground, piped through `tail`. It came back with exit 144 and printed nothing, not even a traceback. 144 is 128+16, so the process got a signal rather than raising a Python error. My best guess is the shell runner killing a long foreground job, but I couldn't confirm that. Rerunning the exact same command in the background, with output going to a log file, worked. I also added a progress line every 10 s of video, so a long run isn't silent any more. Not really fixed, just worked around: long runs go in the background.

2026-12-10 — pandas not installed
`plot_tracks.py` used pandas for the groupby, but ultralytics 8.4 doesn't pull pandas in any more (it uses polars now). I rewrote it with the csv module instead of adding a dependency just for one script.

2026-12-10 — tracking pass crawling, ultralytics was on the CPU
The background pass ran for 14+ minutes on a 60 s clip without finishing. `select_device(None)` in ultralytics 8.4.232 returns `cpu` on this Mac even though `torch.backends.mps.is_available()` is True, so it never touched the GPU. I benchmarked 20 frames of yolo26s: 0.64 s/frame on CPU and 0.10 s/frame on MPS at imgsz 1280 (0.58 vs 0.07 at 960). Decoding the webm is about 5 ms a frame, so that isn't the bottleneck. FIXED: added `--device` and I pass `--device mps`. A full 1816-frame pass now takes a few minutes. I killed the stuck run with `pkill -f "python src/count_junction.py"`, which also killed my own wait loop because its command line contained the same string. That's where the second lot of exit-144s came from.

2026-12-10 — Sherbrooke count line had its directions swapped
I checked each count line by plugging a test point into the same cross-product sign the script uses. For `sherbrooke_west`, a vertical line drawn top to bottom, a car that ends up on the W side gets a negative sign, and I had labelled negative as "into junction". So every eastbound car would have gone on the sheet as westbound and the other way round. Caught it before trusting any numbers. FIXED in zones_pie_ix.json. Lesson: the sign depends on which end of the line you list first, so check every new line with a test point.

2026-12-10 — sidewalk count line sat on top of people waiting for the bus
I'd drawn the first `left_sidewalk` line straight through the bus-stop corner, where a group of people stand around for 20 s. Their foot points wander back and forth over it. The net-crossing rule stops them being counted over and over, but the line still wasn't measuring anyone actually walking. FIXED: moved it down to y≈700 px, below where people stand.

2026-12-10 — far-side right turns mostly missing from the turning table (ByteTrack)
First validation against my hand count for 20-60.6 s: the tool got 13 completed movements against my 27. It found 4 of the 15 W->S right turns. The count lines did much better: 14 cars into the junction across the Sherbrooke west line against my 17 (the U-turn nets to zero), and 10 out across the Pie-IX north line against my 10. So it isn't detection that fails, it's tracking. Between 35 and 48 s the right-turners run along the far side of the junction while the S->N platoon passes in front of them, and ByteTrack drops each car and starts a new ID when it reappears, sometimes three or four times. I ended up with about 19 W-entry fragments for roughly 10 real cars, and almost none of them survive to the S zone. Once the near side is empty (after 51 s) the same movement is tracked fine: 4 of 4.
What I tried:
- stitching fragments in counting.py (end of one track predicts the start of the next within 2 s, same class group): completed movements 13 -> 18, W->S 4 -> 6, and it also stitched the cyclist back together (4 IDs -> 1)
- extrapolating the exit for tracks lost mid-junction (`--infer-exit`): W->S 6 -> 7. Only one more, because most fragments die too far from the S leg. I kept it as an option, off by default, since inferring exits for every W fragment would overcount.
- BoT-SORT with ReID and a 90-frame buffer: see the BoT-SORT entry further down.
I decided NOT to keep stretching the S zone towards the dropped tracks. The zones came from the first trajectory plot, before I hand counted, and fitting them to the hand count would make the validation meaningless. OPEN: this is the main failure case and it's written up in the README.

2026-12-10 — my own hand count was wrong on one line
The tool kept reporting a westbound crossing out over the Sherbrooke line at 25.8 s, which my sheet said should be zero. It was the red car doing the U-turn. I'd written "nets to zero" because it goes in and back out, but it crossed inbound before 20 s, which is outside the validation window. Inside the window it only crosses once, going out. The tool was right and my sheet was wrong. FIXED manual_lines.csv. Worth remembering that the hand count is a measurement too, not gospel.

2026-12-10 — articulated bus entering at the frame edge never crosses the count line
The second articulated bus (W->S at ~52-58 s) gets tracked and classed as a bus, but it never shows up as a crossing of the Sherbrooke west line. Its box first appears clipped by the right edge of the frame, and an 18 m bus box is so long that the bottom-centre point starts out already past x=1640. So it never crosses. Same risk for any long vehicle entering near a line drawn close to the frame edge. OPEN: easy fixes would be a line further from the edge, or the leading edge of the box instead of the centre for vehicles. I haven't changed it because the line is part of what I'm validating.

2026-12-10 — BoT-SORT with ReID didn't fix the far-side right turns either
I hoped ReID and a 90-frame buffer (src/trackers/botsort_junction.yaml) would hold the W->S cars through the occlusion. They didn't. Plain BoT-SORT completed the same 13 of 27 movements as plain ByteTrack, and with stitching 17 against ByteTrack's 18. It did get the Sherbrooke EB line closer (15-16 against 15 by hand, ByteTrack 14). Kept ByteTrack for the final run. OPEN as a failure case, not a bug.

2026-12-10 — YOLO26m was worse than YOLO26s, not better
I ran the medium model in case the small one was missing the half-hidden cars. With ByteTrack and stitching it completed 16 of 27 against 18, found 4 of the 15 W->S right turns against 6, and the Sherbrooke EB line came out at 13 against 14. (I ran it at the same time as another pass, so I don't have a clean timing for it.) So the detector isn't the bottleneck here, tracking through occlusion is. Staying on yolo26s.

2026-12-10 — stitching joined the wrong pieces at least once
In the final run, track 989 (stitched from 989, 1126 and 1271) comes out as an S->S U-turn, which nobody did. It looks like an S->N car whose exit piece got lost, with a different fragment attached instead. So stitching isn't free: it gains five completed movements in the window but adds at least one false one. OPEN. A tighter radius or a heading check would probably stop this one, but I'm not tuning it on the same 41 s I validate on.

2026-12-10 — the yolo26m and final runs overlapped on the GPU
I started the final annotated run while the yolo26m experiment was still going. Both finished fine, but the final run took 526 s of wall time, which isn't a fair number for the README. FIXED: reran the final command on its own just for the timing.

2026-12-25 — README recount command gave the wrong bins
Final read-through. The recount command in the README had no --clock, so anyone running it got bins labelled "0 min" instead of 14:15, which doesn't match the count sheet the README describes. Same for the exp_* recounts I committed, which were made without --clock. FIXED in the README (command now has --clock), and the Files section says the exp_* sheets use "0 min". I didn't regenerate those folders, since only the bin label differs.
Also fixed: the README said I picked the clip partly because it's hard, which isn't true, it's the open-licence footage I could find. A comment in counting.py still said a YOLO pass takes 13 minutes, it's about 6.
Checked and fine: the video download URL (82 MB, 200), the Commons page, the Ultralytics docs links, the three arXiv IDs against their titles and authors, the 15-per-movement and 33-of-35 line numbers against validation.csv, the weights auto-download into weights/. The FHWA page returned a 500 to curl and the Montreal portal a 403 until I sent a browser user agent, so I only know the FHWA URL from a search result listing, not from fetching it.

2026-12-25 — closing out this round
Finished: script, outputs, hand-count validation, README, limitations. Open: far-side right turns hidden behind near-side traffic (cars -38%, all classes -33% in the movements), the wrong S->S stitch (track 989), pedestrians not validated, bus clipped by the frame edge, compass names inferred and at odds with the city's count, zones drawn on the same clip they're tested on. Next, in order: fixed-mast footage, a longer clip, zones drawn on one clip and tested on another, a stricter stitching rule. The README has a Status and next steps section with the same list.
