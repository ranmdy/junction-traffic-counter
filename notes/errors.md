# Errors and dev diary

2026-12-09 — ultralytics install very slow
Set up a uv venv on Python 3.12 (system python3 is 3.14, and I didn't want to bet on torch wheels for it) and ran `uv pip install ultralytics lap`. It hadn't finished after 10 minutes. Probably the torch download, and a few other projects were installing packages on this machine at the same time. It's still running in the background. STILL OPEN: I haven't checked whether YOLO26 weights (`yolo26n.pt` etc.) load in the installed version yet. PyPI shows ultralytics 8.4.231 as the latest.

2026-12-09 — disk nearly full
`df` shows 93% used, about 34 GB free. That's fine for one 82 MB clip and the nano/small weights, but I shouldn't keep a lot of annotated video renders around. Big files stay in data/raw and outputs/, and both are left out of anything that gets committed.

2026-12-09 — footage only 60 s long
The open-licence clip I'm using (Pie-IX / Sherbrooke, Montreal, see data/SOURCE.md) runs only 60.6 s. A 15-minute bin sheet will have a single partial bin. The binning code still needs to be written for real-length footage. The tool needs a longer recording of the user's own to show more than one bin. OPEN.

2026-12-09 — camera view only shows part of the junction
Looking at the frames, the camera is at street level on one corner. It sees the far approach and the cross traffic well, but the near legs are mostly off-screen. Turning movements can only be worked out for the approaches that are actually visible, so the zones have to be drawn to match. Noting it now so I don't claim a full four-leg TMC later.
