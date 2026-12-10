# Errors and dev diary

2026-12-09 — ultralytics install very slow
Set up a uv venv on Python 3.12 (system python3 is 3.14, and I didn't want to bet on torch wheels for it) and ran `uv pip install ultralytics lap`. It hadn't finished after 10 minutes. Probably the torch download, and a few other projects were installing packages on this machine at the same time. That background job got killed when my session ended, so the next day I just reran the same uv command and it finished in a few minutes. FIXED 2026-12-10: ultralytics 8.4.232, torch 2.15.0, MPS available on the M5. YOLO26 exists in this version. `yolo26n.pt`, `yolo26s.pt` and `yolo26m.pt` all downloaded from the ultralytics assets release v8.4.0 and loaded with the 80 COCO classes, so I didn't need to fall back to an older YOLO.

2026-12-09 — disk nearly full
`df` shows 93% used, about 34 GB free. That's fine for one 82 MB clip and the nano/small weights, but I shouldn't keep a lot of annotated video renders around. Big files stay in data/raw and outputs/, and both are left out of anything that gets committed.

2026-12-09 — footage only 60 s long
The open-licence clip I'm using (Pie-IX / Sherbrooke, Montreal, see data/SOURCE.md) runs only 60.6 s. A 15-minute bin sheet will have a single partial bin. The binning code still needs to be written for real-length footage. The tool needs a longer recording of the user's own to show more than one bin. OPEN.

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
