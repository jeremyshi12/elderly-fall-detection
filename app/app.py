# AI attribution: Initial implementation generated with Claude Code; the
# FallDetector methods add_frame/_score_window/finish are by Jeremy Shi.
# Later changes by Jeremy Shi: interval filtering and gap-aware window
# scheduling in add_frame; removed the still-time indicator. See ATTRIBUTION.md.
"""Live fall-detection app: MediaPipe pose -> 1 s window features -> model -> alert state machine -> CLIP check.

Everything reuses the project code: pose from src/extract_pose.py, window features
from src/build_features.py (the same functions as training), the model loader from
src/modeling.py, the state machine from src/alert_logic.py and CLIP from
src/clip_verify.py. Design notes and assumptions: docs/app.md.

Usage:
    python app/app.py                                          # webcam 0, UP-Fall model
    python app/app.py --source path/to/video.mp4
    python app/app.py --source data/urfall/fall-01-cam0-rgb --model models/best_model.joblib
    python app/app.py --sensitivity elderly --no-clip
    python app/app.py --selftest                               # headless check, writes results/app_selftest.json

Press q in the video window to quit.
"""

import argparse
import datetime
import json
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import alert_logic as al  # noqa: E402
from build_features import per_frame, window_features  # noqa: E402
from extract_pose import draw_skeleton, iter_frames, make_landmarker  # noqa: E402
from modeling import load_model  # noqa: E402

DEFAULT_MODEL = ROOT / "models" / "upfall_model.joblib"
# Risk-stratified settings (a settings choice, not a medical claim; see docs/app.md)
SENSITIVITY = {
    "normal": {"fall_threshold": 0.5, "watch_s": 10.0},
    "elderly": {"fall_threshold": 0.35, "watch_s": 6.0},
}
# Frame rate each model's training windows were built at; frames above it are skipped so
# per-frame velocities match training (UR Fall 30 fps, UP-Fall ~18 fps).
MODEL_FPS = {"best_model.joblib": 30.0, "upfall_model.joblib": 18.0}
COLORS = {al.NORMAL: (60, 160, 60), al.CANDIDATE: (0, 165, 255), al.WATCH: (0, 165, 255), al.ALERT: (40, 40, 220)}


def webcam_frames(index=0):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Could not open webcam {index}")
    t0, i = time.monotonic(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, int((time.monotonic() - t0) * 1000), frame
            i += 1
    finally:
        cap.release()


class FallDetector:

    def __init__(self, model_path, sensitivity="normal", use_clip=True, process_fps=None, log=print):
        self.model, self.features = load_model(model_path)
        self.model_name = Path(model_path).name
        cfg = SENSITIVITY[sensitivity]
        self.sensitivity = sensitivity
        self.sm = al.AlertStateMachine(fall_threshold=cfg["fall_threshold"],
                                       watch_windows=int(round(cfg["watch_s"] / al.STRIDE_S)))
        self.use_clip = use_clip
        self.process_fps = process_fps or MODEL_FPS.get(self.model_name, 30.0)
        self.log = log
        self.frames = deque()            # (t_s, xy[33,2] or NaN) for the last ~2 s
        self.seg_lengths = []            # per-frame body-segment sums, for the running body-length median
        self.intervals = deque(maxlen=300)
        self.last_t = None
        self.next_emit = None
        self.prob = None
        self.window_feats = {}
        self.suppressed = None           # CLIP prompt that suppressed the current alert, if any
        self.stats = {"windows": 0, "windows_scored": 0, "candidates": 0, "alerts": 0, "suppressed": 0}
        self.events = []
        if use_clip:
            from clip_verify import classify_images, load_clip, vetoes
            self._classify, self._vetoes = classify_images, vetoes
            t0 = time.time()
            load_clip()
            self.log(f"CLIP loaded in {time.time() - t0:.1f}s")

    def want_frame(self, t):
        """Skip frames that come faster than the model's training frame rate."""
        return self.last_t is None or t - self.last_t >= 1.0 / self.process_fps - 0.004

    def add_frame(self, t, landmarks, width, height, bgr):
        """Add one processed frame; returns True when a new window was scored."""
        xy = np.full((33, 2), np.nan)
        if landmarks:
            xy = np.array([[lm.x * width, lm.y * height] for lm in landmarks])
            seg = per_frame(xy[None])[3][0]
            if np.isfinite(seg):
                self.seg_lengths.append(seg)
        if self.last_t is not None:
            interval = t - self.last_t
            if 0 < interval <= al.STRIDE_S:
                self.intervals.append(interval)
        self.last_t = t
        self.frames.append((t, xy))
        while self.frames and self.frames[0][0] < t - 2 * al.WINDOW_S:
            self.frames.popleft()
        if not self.intervals:
            return False
        dt = float(np.median(self.intervals))
        if self.next_emit is None:
            # a 1 s window of N frames spans N-1 intervals: at 30 fps, frames 0..29 end at t = 1 s - dt.
            # Emit at that frame (half a frame of tolerance), then every STRIDE_S, so windows match training.
            self.next_emit = self.frames[0][0] + al.WINDOW_S - 1.5 * dt
        if t + 1e-9 < self.next_emit:
            return False
        # after a stream gap next_emit is in the past: fast-forward past the missed slots
        # instead of scoring stale windows back-to-back, then resume on the normal stride
        while t - self.next_emit > al.STRIDE_S:
            self.next_emit += al.STRIDE_S
        self.next_emit += al.STRIDE_S
        self._score_window(t, dt, bgr)
        return True

    def _score_window(self, t, dt, bgr):
        # the same window as training: frames in (t - 1 s, t], i.e. 30 frames at 30 fps
        win = [(ft, fxy) for ft, fxy in self.frames if ft > t - al.WINDOW_S + dt / 2]
        times = np.array([ft for ft, _ in win])
        xy = np.stack([fxy for _, fxy in win])
        hip, shoulder, ankle, _ = per_frame(xy)
        self.stats["windows"] += 1
        self.prob, self.window_feats = None, {}
        if self.seg_lengths:
            body_len = float(np.median(self.seg_lengths))  # running estimate; training used the per-trial median
            feats = window_features(xy, times, hip, shoulder, ankle, body_len, dt)
            self.window_feats = feats
            if not any(np.isnan(feats[f]) for f in self.features):
                row = pd.DataFrame([[feats[f] for f in self.features]], columns=self.features)
                self.prob = float(self.model.predict_proba(row)[0, 1])
                self.stats["windows_scored"] += 1
        before = self.sm.state
        resolved = self.sm.step(self.prob, t)
        self._after_step(before, resolved, t, bgr)

    def finish(self, t, bgr):
        """End of a recorded input: apply the state machine's end-of-clip policy (hold the last state)."""
        if self.sm.state in (al.CANDIDATE, al.WATCH):
            self.log(f"t={t:7.2f}s end of input during {self.sm.state}: holding the last state for "
                     f"{self.sm.watch_remaining_s:.1f}s (END_OF_CLIP_POLICY={al.END_OF_CLIP_POLICY})")
        before = self.sm.state
        for ev in self.sm.finish():
            self._after_step(before, ev, ev.end_time_s, bgr, extrapolated=True)
            before = self.sm.state

    def _after_step(self, before, resolved, t, bgr, extrapolated=False):
        after = self.sm.state
        if after == al.CANDIDATE and before != al.CANDIDATE:
            self.stats["candidates"] += 1
        if before != after:
            p = "none" if self.prob is None else f"{self.prob:.2f}"
            self.log(f"t={t:7.2f}s {before} -> {after} (window p_fall={p})")
            self.events.append({"t_s": round(t, 2), "from": before, "to": after, "p_fall": self.prob,
                                "extrapolated": extrapolated})
        if after == al.NORMAL:
            self.suppressed = None
        if resolved is not None and resolved.outcome == "alert":
            verdict = self._classify([Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))])[0] \
                if self.use_clip else None
            record = {"t_s": round(t, 2), "candidate_t_s": round(resolved.candidate_time_s, 2),
                      "vote": resolved.vote, "extrapolated": resolved.extrapolated,
                      "clip_top": verdict["top"] if verdict else None}
            if verdict and self._vetoes(verdict):
                self.stats["suppressed"] += 1
                self.suppressed = verdict["top"]
                record["outcome"] = "suppressed"
                self.log(f"t={t:7.2f}s ALERT suppressed by CLIP: {verdict['top']}")
            else:
                self.stats["alerts"] += 1
                record["outcome"] = "alert"
                note = f" (CLIP: {verdict['top']})" if verdict else " (CLIP off)"
                self.log(f"t={t:7.2f}s *** FALL ALERT ***{note}")
            self.events.append({"alert": record})

    def banner(self):
        state = self.sm.state
        if state == al.ALERT and self.suppressed:
            return f"ALERT SUPPRESSED by CLIP ({self.suppressed})", (120, 120, 120)
        if state in (al.CANDIDATE, al.WATCH):
            return f"CANDIDATE - WATCH {self.sm.watch_remaining_s:4.1f}s left", COLORS[state]
        if state == al.ALERT:
            return "FALL ALERT", COLORS[state]
        return "NORMAL", COLORS[state]

    def draw(self, bgr):
        h, w = bgr.shape[:2]
        text, color = self.banner()
        cv2.rectangle(bgr, (0, 0), (w, 34), color, -1)
        cv2.putText(bgr, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        p = "--" if self.prob is None else f"{self.prob:.2f}"
        speed = self.window_feats.get("kp_speed_mean", np.nan)
        lines = [f"p_fall {p}  | mode {self.sensitivity} (thr {self.sm.fall_threshold})  | {self.model_name}",
                 f"windows {self.stats['windows']}  candidates {self.stats['candidates']}  "
                 f"alerts {self.stats['alerts']}  suppressed {self.stats['suppressed']}",
                 "Exploratory mobility indicator (not a medical assessment):",
                 f"  mean keypoint speed {speed:.2f} body lengths/s"
                 if np.isfinite(speed) else "  mean keypoint speed --"]
        # dark translucent panel behind the text (text is drawn once; an outline pass misaligns in OpenCV 5)
        top = h - 12 - 18 * len(lines)
        panel = bgr.copy()
        cv2.rectangle(panel, (0, top), (w, h), (0, 0, 0), -1)
        bgr = cv2.addWeighted(panel, 0.55, bgr, 0.45, 0)
        for k, line in enumerate(lines):
            y = h - 12 - 18 * (len(lines) - 1 - k)
            cv2.putText(bgr, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return bgr


def detect_pose(landmarker, bgr, ts_ms):
    """MediaPipe pose for one BGR frame (VIDEO mode; ts_ms must increase); the 33 landmarks or None."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
    return result.pose_landmarks[0] if result.pose_landmarks else None


def run(source, model_path=DEFAULT_MODEL, sensitivity="normal", use_clip=True, headless=False, fps=30.0,
        process_fps=None, quiet=False, on_frame=None):
    """Run the app on one source; returns the detector (stats + event log).

    on_frame(detector, bgr, landmarks, t), if given, is called for every input frame (including
    frames skipped for the processing rate), with the latest landmarks; app/web_app.py uses it
    to write an annotated video."""
    def log(msg):
        if not quiet:
            print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)

    detector = FallDetector(model_path, sensitivity, use_clip, process_fps, log)
    log(f"source={source} model={detector.model_name} sensitivity={sensitivity} "
        f"(threshold {detector.sm.fall_threshold}, watch {detector.sm.watch_windows * al.STRIDE_S:.0f}s) "
        f"clip={'on' if use_clip else 'off'} processing up to {detector.process_fps:.0f} fps")
    live = str(source).isdigit()
    frames = webcam_frames(int(source)) if live else iter_frames(Path(source), fps)
    last_bgr, landmarks, t = None, None, 0.0
    with make_landmarker() as landmarker:
        for _, ts_ms, bgr in frames:
            t = ts_ms / 1000.0
            if detector.want_frame(t):
                landmarks = detect_pose(landmarker, bgr, ts_ms)
                detector.add_frame(t, landmarks, bgr.shape[1], bgr.shape[0], bgr)
                last_bgr = bgr
                if not headless:
                    shown = draw_skeleton(bgr.copy(), landmarks) if landmarks else bgr.copy()
                    cv2.imshow("Fall detection", detector.draw(shown))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if on_frame is not None:
                on_frame(detector, bgr, landmarks, t)
    if not live and last_bgr is not None:
        detector.finish(t, last_bgr)
    if not headless:
        cv2.destroyAllWindows()
    log(f"done: {detector.stats}")
    return detector


def selftest():
    """Headless run on UR Fall fall-01 (must alert) and adl-01 (must stay quiet) with the UR Fall model."""
    model = ROOT / "models" / "best_model.joblib"
    cases = {"fall-01-cam0-rgb": "alert", "adl-01-cam0-rgb": "no alert"}
    out = {"model": "models/best_model.joblib", "sensitivity": "normal", "clip": "on",
           "note": "Smoke test of the app pipeline. best_model.joblib was trained on all UR Fall windows, "
                   "including these two clips, so this checks the app's plumbing, not the model's accuracy.",
           "cases": {}}
    for seq, expected in cases.items():
        print(f"\n=== self-test: {seq} (expect {expected}) ===")
        d = run(ROOT / "data" / "urfall" / seq, model, headless=True)
        got = "alert" if d.stats["alerts"] > 0 else "no alert"
        out["cases"][seq] = {"expected": expected, "got": got, "passed": got == expected,
                             "stats": d.stats, "events": d.events}
        print(f"=== {seq}: expected {expected}, got {got} -> {'PASS' if got == expected else 'FAIL'} ===")
    out["passed"] = all(c["passed"] for c in out["cases"].values())
    (ROOT / "results" / "app_selftest.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(f"\nself-test {'PASSED' if out['passed'] else 'FAILED'} -> results/app_selftest.json")
    return out["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="0", help="webcam index (default 0), a video file, or a frame folder")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="models/upfall_model.joblib (default) or models/best_model.joblib")
    parser.add_argument("--sensitivity", choices=list(SENSITIVITY), default="normal",
                        help="normal: threshold 0.5, 10 s watch; elderly: threshold 0.35, 6 s watch")
    parser.add_argument("--no-clip", action="store_true", help="skip the CLIP check at alert time (faster)")
    parser.add_argument("--headless", action="store_true", help="no video window; console log only")
    parser.add_argument("--fps", type=float, default=30.0, help="frame rate of a frame folder without timestamps")
    parser.add_argument("--process-fps", type=float, help="override the model's processing frame rate")
    parser.add_argument("--selftest", action="store_true", help="run the headless UR Fall self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    run(args.source, args.model, args.sensitivity, not args.no_clip, args.headless, args.fps, args.process_fps)


if __name__ == "__main__":
    main()
