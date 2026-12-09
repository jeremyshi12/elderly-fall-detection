# Web App

Code: [`app/web_app.py`](../app/web_app.py) and its page [`app/templates/web_app.html`](../app/templates/web_app.html).

## Running It

Run `python app/web_app.py`, then open **http://127.0.0.1:5000**. Stop it with Ctrl+C.
- **Local only:** the server binds to 127.0.0.1, so nothing on the network can reach it.
- **Use the IP address, not `localhost`.** On macOS the AirPlay Receiver also listens on port 5000 and can answer `localhost:5000`. Alternatively, run on another port with `--port 5001`.
- **`--no-clip`** turns the CLIP check off, as in the desktop app.

## How It Works

- **Reuse:** Flask is only the web layer. Detection is `FallDetector`, `detect_pose` and `run` from [`app/app.py`](../app/app.py), so it uses the same code as the desktop app ([`app.md`](app.md)):
  - pose helpers;
  - window features;
  - model loader;
  - state machine;
  - CLIP veto rule: bed or standing suppresses the alert; "empty room" never does.
- **Live camera:**
  - **Request:** the page sends webcam frames as JPEGs (at most 640 px wide) to `/api/frame`, with a session id created on page load. It keeps one request in flight at a time.
  - **Server:** each session has its own MediaPipe tracker and `FallDetector`.
  - **Reply:** the state, p_fall, the alert and CLIP-suppressed flags, the event log, and the 33 skeleton points (normalised x, y). The page draws the skeleton over the video.
  - **Reset:** pressing Reset, or changing the model or sensitivity, drops the session on the server.
- **Upload video:**
  - `/upload` saves the file to a temp file and runs `app.run()` on it headless. That is the desktop app's video-file loop, including the end-of-clip `hold_last` rule.
  - The upload is deleted as soon as the analysis finishes.
  - The page shows the verdict, the counts and the event list.
  - It also writes an annotated H.264 MP4 to download: skeleton, state banner and info panel, with the final state held for 2 s. The annotated copy stays in a temporary folder until the web app is stopped (Ctrl+C), which deletes it.

## Timing Approximations in Live Mode (vs Training)

1. **Timestamps** are the browser's capture times (`performance.now()`), not camera hardware timestamps.
2. **Frame rate:**
   - **Sending:** the browser sends at most the selected model's training rate (UP-Fall 18 fps, UR Fall 30 fps), and the server skips anything faster, as `app.py` does.
   - **Actual rate:** whatever the request round trip allows, shown on the page.
   - **Below the training rate:** a 1 s window holds fewer frames than in training. Features are in per-second units, so the window length is unaffected, but velocity noise differs.
   - **30 fps input:** the UP-Fall model keeps every second frame, so it processes about 15 fps, the same as the desktop app.
3. **Windows and body length:** windows are 1 s by time, scored every 0.5 s. Body length is a running median, as in `app.py` ([`app.md`](app.md), assumption 3).
4. **No end-of-clip rule:** a live stream has no end, so `hold_last` never applies. A watch ends only through recovery, alert or expiry.
5. **Compression:** frames are JPEG-compressed in transit, which moves landmarks slightly. For comparison, re-encoding `fall-01` as an MP4 shifted window probabilities by about 0.03.

## What Was Checked

- **Desktop self-test:** `app/app.py --selftest` still passes, and `results/app_selftest.json` is unchanged.
- **Live endpoint:** all 160 `fall-01` frames posted to `/api/frame` with curl returned the state and either 33 skeleton points or `null` when no pose was found. The windows matched the desktop app: candidate at 1.47 s, p_fall 0.70.
- **Live alert reporting:** a detector driven to ALERT reports `alert: true` and the CLIP verdict in the event log.
- **Upload:**
  - `fall-01` with the UR Fall model gives FALL ALERT, with CLIP answering "lying on the floor".
  - `adl-01` with the UR Fall model gives no alert.
- **Not tested:** a real webcam in a browser, which needs a person in front of the camera.
