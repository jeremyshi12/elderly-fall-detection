# AI attribution: Initial implementation generated with Claude Code.
# Later changes by Jeremy Shi: call sites for the new draw() signature. See ATTRIBUTION.md.
"""Local web UI for the fall detector (Flask, bound to 127.0.0.1 only).


Live camera: the browser posts webcam JPEG frames to /api/frame; per browser session the server
            runs the same pipeline as app/app.py and returns the state, p_fall and the skeleton.
Upload video: /upload runs app/app.py's video-file loop on the uploaded clip and shows the event
            list, the verdict and the counts, plus an annotated MP4 to download.

All detection code is reused, not re-implemented: FallDetector, detect_pose and run from
app/app.py, which use src/extract_pose.py (pose), src/build_features.py (window features),
src/modeling.py (model loader), src/alert_logic.py (state machine) and src/clip_verify.py (CLIP).
Flask is only the web layer. Notes and the live-mode timing approximations: docs/web_app.md.

Example:
    python app/web_app.py            # then open http://127.0.0.1:5000
"""

import argparse
import atexit
import datetime
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file
from mediapipe.tasks.python import vision

import app as desktop  # app/app.py; importing it also puts src/ on the path
import alert_logic as al
from extract_pose import draw_skeleton, make_landmarker

HOST = "127.0.0.1"  # local only
MODELS = {name: desktop.ROOT / "models" / name for name in ("upfall_model.joblib", "best_model.joblib")}
DEFAULT_MODEL = "upfall_model.joblib"
SESSION_IDLE_S = 600   # live sessions with no frame for 10 min are dropped
HOLD_END_S = 2.0       # the annotated video ends with the final state held on the last frame for 2 s
CONNECTIONS = [[c.start, c.end] for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]

server = Flask(__name__)
server.config["MAX_CONTENT_LENGTH"] = 1024 ** 3  # uploads up to 1 GB
USE_CLIP = True
_output_dir = None
outputs = {}  # token -> annotated video path


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def output_dir():
    """Temp folder for annotated videos: created on first use, deleted when the server exits."""
    global _output_dir
    if _output_dir is None:
        _output_dir = Path(tempfile.mkdtemp(prefix="fall_web_"))
        atexit.register(shutil.rmtree, _output_dir, ignore_errors=True)
    return _output_dir


# ---------------------------------------------------------------- live mode

class LiveSession:
    """One browser session: its own pose tracker (VIDEO mode keeps per-stream state) and FallDetector."""

    def __init__(self, sid, model, sensitivity):
        self.sid, self.model, self.sensitivity = sid, model, sensitivity
        self.detector = desktop.FallDetector(MODELS[model], sensitivity, USE_CLIP,
                                             log=lambda m: log(f"[live {sid[:8]}] {m}"))
        self.landmarker = make_landmarker()
        self.lock = threading.Lock()
        self.landmarks = None
        self.last_ts_ms = -1
        self.t0 = self.last_seen = time.monotonic()

    def close(self):
        with self.lock:
            self.landmarker.close()


sessions, sessions_lock = {}, threading.Lock()


def get_session(sid, model, sensitivity):
    """The session for sid; a new one if it is unknown or its model/sensitivity changed."""
    with sessions_lock:
        now = time.monotonic()
        for k in [k for k, s in sessions.items() if now - s.last_seen > SESSION_IDLE_S]:
            sessions.pop(k).close()
        s = sessions.get(sid)
        if s is not None and (s.model, s.sensitivity) != (model, sensitivity):
            sessions.pop(sid).close()
            s = None
        if s is None:
            s = sessions[sid] = LiveSession(sid, model, sensitivity)
            log(f"[live {sid[:8]}] new session: {model}, {sensitivity}")
        s.last_seen = now
        return s


def form_settings():
    model = request.form.get("model", DEFAULT_MODEL)
    sensitivity = request.form.get("sensitivity", "normal")
    if model not in MODELS or sensitivity not in desktop.SENSITIVITY:
        abort(400, "unknown model or sensitivity")
    return model, sensitivity


def event_rows(detector):
    """detector.events -> display rows (candidate / watch / cancelled / expired / alert / suppressed / re-armed)."""
    rows, resolved = [], iter(detector.sm.events)  # al.Event objects, one per candidate, in order
    watch_s = detector.sm.watch_windows * al.STRIDE_S
    for e in detector.events:
        if "alert" in e:
            a = e["alert"]
            if a["outcome"] == "suppressed":
                kind, text = "suppressed", f"Alert suppressed by CLIP: {a['clip_top']}"
            else:
                kind, text = "alert", "FALL ALERT" + (f" (CLIP: {a['clip_top']})" if a["clip_top"] else " (CLIP off)")
            rows.append({"t_s": a["t_s"], "kind": kind, "text": text, "held": a["extrapolated"]})
            continue
        frm, to, p = e["from"], e["to"], e["p_fall"]
        if to == al.CANDIDATE:
            kind, text = "candidate", "Candidate" + ("" if p is None else f": window p_fall {p:.2f}")
        elif to == al.WATCH:
            kind, text = "watch", f"Watch started ({watch_s:.0f} s)"
        elif frm in (al.CANDIDATE, al.WATCH):
            ev = next(resolved, None)
            if to == al.ALERT:
                continue  # the alert row (alert or CLIP-suppressed) follows
            if ev is not None and ev.outcome == "expired":
                kind, text = "expired", "Watch over: too few fall windows at the end, no alert"
            else:
                kind, text = "cancelled", "Cancelled: person recovered (3 normal windows)"
        else:
            kind, text = "rearmed", "Back to NORMAL after the alert (person recovered)"
        rows.append({"t_s": e["t_s"], "kind": kind, "text": text, "held": e["extrapolated"]})
    return rows


def live_status(s):
    d = s.detector
    state = d.sm.state
    intervals = list(d.intervals)
    return {
        "state": state,
        "banner": d.banner()[0],
        "level": "suppressed" if state == al.ALERT and d.suppressed else state.lower(),
        "watch_remaining_s": round(d.sm.watch_remaining_s, 1) if state in (al.CANDIDATE, al.WATCH) else None,
        "probability": None if d.prob is None else round(d.prob, 4),
        "alert": state == al.ALERT and not d.suppressed,
        "suppressed": d.suppressed,
        "stats": d.stats,
        "processing_fps": round(1.0 / float(np.median(intervals[-30:])), 1) if intervals else None,
        "target_fps": d.process_fps,
        "skeleton": [[round(lm.x, 4), round(lm.y, 4)] for lm in s.landmarks] if s.landmarks else None,
        "events": event_rows(d)[-50:],
    }


@server.post("/api/frame")
def api_frame():
    """One webcam frame: form fields session, t_ms (capture time, ms), model, sensitivity; file frame (JPEG)."""
    sid = request.form.get("session", "")
    if not 8 <= len(sid) <= 64:
        abort(400, "missing session id")
    model, sensitivity = form_settings()
    file = request.files.get("frame")
    bgr = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR) if file else None
    if bgr is None:
        abort(400, "frame is not a readable image")
    s = get_session(sid, model, sensitivity)
    with s.lock:
        try:
            ts_ms = int(float(request.form["t_ms"]))  # capture time from the browser
        except (KeyError, ValueError):
            ts_ms = int((time.monotonic() - s.t0) * 1000)  # no capture time sent: server arrival time
        processed = False
        # Same per-frame steps as app.run(): skip frames above the model's training fps, pose, add to window
        if ts_ms > s.last_ts_ms and s.detector.want_frame(ts_ms / 1000.0):
            s.landmarks = desktop.detect_pose(s.landmarker, bgr, ts_ms)
            s.detector.add_frame(ts_ms / 1000.0, s.landmarks, bgr.shape[1], bgr.shape[0], bgr)
            s.last_ts_ms, processed = ts_ms, True
        out = live_status(s)
    out["processed"] = processed
    return jsonify(out)


@server.post("/api/reset")
def api_reset():
    s = None
    with sessions_lock:
        s = sessions.pop(request.form.get("session", ""), None)
    if s is not None:
        s.close()
        log(f"[live {s.sid[:8]}] reset")
    return jsonify({"ok": True, "reset": s is not None})


# ---------------------------------------------------------------- upload mode

def make_writer(path, fps, width, height):
    """MP4 writer: H.264 ('avc1') if this OpenCV build can write it (plays in browsers), else MPEG-4 ('mp4v')."""
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    return None


def analyse_video(path, model, sensitivity, annotate=True):
    """app.run() on a video file (headless), plus an annotated copy written frame by frame."""
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    out_path = output_dir() / f"{uuid.uuid4().hex}.mp4"
    state = {"writer": None, "last": None}

    def on_frame(d, bgr, landmarks, t):
        if state["writer"] is None:
            state["writer"] = make_writer(out_path, src_fps, bgr.shape[1], bgr.shape[0]) or False
        if state["writer"]:
            shown = draw_skeleton(bgr.copy(), landmarks) if landmarks else bgr.copy()
            state["writer"].write(d.draw(shown))
            state["last"] = (bgr, landmarks, t)

    t0 = time.time()
    d = desktop.run(path, MODELS[model], sensitivity, USE_CLIP, headless=True,
                    on_frame=on_frame if annotate else None)
    token = None
    if state["writer"]:
        if state["last"] is not None:  # show the final state (e.g. an alert held past the end of the video)
            bgr, landmarks, t = state["last"]
            shown = draw_skeleton(bgr.copy(), landmarks) if landmarks else bgr.copy()
            for _ in range(int(HOLD_END_S * src_fps)):
                state["writer"].write(d.draw(shown.copy()))
        state["writer"].release()
        token = out_path.stem
        outputs[token] = out_path
    stats, rows = d.stats, event_rows(d)
    if stats["alerts"]:
        verdict, level = "FALL ALERT", "alert"
    elif stats["suppressed"]:
        verdict, level = "Alert suppressed by CLIP", "suppressed"
    else:
        verdict, level = "No fall alert", "normal"
    return {"verdict": verdict, "level": level, "stats": stats, "rows": rows,
            "duration_s": round(d.last_t or 0.0, 1), "processing_fps": d.process_fps,
            "elapsed_s": round(time.time() - t0, 1), "held": any(r["held"] for r in rows),
            "download": token}


@server.post("/upload")
def upload():
    model, sensitivity = form_settings()
    file = request.files.get("video")
    ctx = {"mode": "upload", "model": model, "sensitivity": sensitivity}
    if file is None or not file.filename:
        return render_page(**ctx, error="Choose a video file first.")
    suffix = Path(file.filename).suffix.lower()[:8] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        file.save(tmp)
    tmp_path = Path(tmp.name)
    log(f"[upload] {file.filename} ({tmp_path.stat().st_size / 1e6:.1f} MB), {model}, {sensitivity}")
    try:
        result = analyse_video(tmp_path, model, sensitivity)
        result["filename"] = file.filename
        return render_page(**ctx, result=result)
    except SystemExit as e:  # iter_frames() exits on a video it cannot open
        return render_page(**ctx, error=f"Could not read the video ({e}).")
    finally:
        tmp_path.unlink(missing_ok=True)  # the uploaded file is deleted right away


@server.get("/download/<token>")
def download(token):
    path = outputs.get(token)
    if path is None or not path.exists():
        abort(404)
    return send_file(path, mimetype="video/mp4", as_attachment=True, download_name="fall_detection_annotated.mp4")


# ---------------------------------------------------------------- page

def render_page(mode="live", model=DEFAULT_MODEL, sensitivity="normal", result=None, error=None):
    return render_template("web_app.html", mode=mode, model=model, sensitivity=sensitivity, result=result,
                           error=error, models=list(MODELS), sensitivities=desktop.SENSITIVITY,
                           model_fps={m: desktop.MODEL_FPS.get(m, 30.0) for m in MODELS},
                           connections=CONNECTIONS, use_clip=USE_CLIP)


@server.get("/")
def index():
    return render_page(mode="upload" if request.args.get("mode") == "upload" else "live")


def main():
    global USE_CLIP
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-clip", action="store_true", help="skip the CLIP check at alert time")
    args = parser.parse_args()
    USE_CLIP = not args.no_clip
    if USE_CLIP:  # load CLIP once at startup (first run downloads ~600 MB), not on the first alert
        from clip_verify import load_clip
        t0 = time.time()
        load_clip()
        log(f"CLIP loaded in {time.time() - t0:.1f}s")
    log(f"open http://{HOST}:{args.port}  (local only; Ctrl+C to stop)")
    server.run(host=HOST, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
