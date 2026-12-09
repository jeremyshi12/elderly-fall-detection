# AI attribution: Initial implementation generated with Claude Code.
# Later changes by Jeremy Shi: atomic pose-model download (.part then rename).
# See ATTRIBUTION.md.
"""Extract MediaPipe Pose landmarks from a folder of frames or a video file.

Writes one CSV row per (frame, landmark) for every frame where a pose is
detected: frame_idx, landmark_id, x, y, z, visibility, world_x, world_y, world_z.
x/y are image-coordinate landmarks normalized to [0, 1] by image width/height;
z is relative depth with the hips as origin. world_x/y/z are MediaPipe's world
landmarks in meters, origin at the hip midpoint (blank if unavailable).
Frame sequences run in VIDEO mode with increasing timestamps so the landmarker
tracks the person across frames.
Frames with no detected pose produce no rows, so gaps in frame_idx mark misses.
frame_idx is 0-based in sorted filename order (UR Fall file -001.png is frame 0).

A sidecar <output>.frames.csv lists every frame: frame_idx, timestamp_ms,
pose_detected. Timestamps come from the file names when they are capture times
(UP-Fall: 2018-07-04T12_21_15.988990.png, irregular ~18 fps); otherwise they
are frame_idx / --fps (UR Fall: 30 fps) or the video's own frame rate.

Example:
    python src/extract_pose.py data/urfall/fall-01-cam0-rgb \
        --output data/pose/fall-01-cam0-rgb.csv \
        --summary results/pose_sanity_summary.json
"""

import argparse
import csv
import datetime
import json
import re
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# Official Pose Landmarker models. Full is the default (better on the lying-down
# phase of a fall, see docs/pose_model_comparison.md); Lite stays available via --model.
MODEL_URLS = {
    name: f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/{name}/float16/latest/{name}.task"
    for name in ("pose_landmarker_full", "pose_landmarker_lite")
}
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
CSV_HEADER = ["frame_idx", "landmark_id", "x", "y", "z", "visibility", "world_x", "world_y", "world_z"]


def natural_key(path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.name)]


def filename_times_ms(files):
    """Capture times in ms from names like 2018-07-04T12_21_15.988990.png, or None."""
    try:
        times = [datetime.datetime.strptime(p.stem, "%Y-%m-%dT%H_%M_%S.%f").timestamp() for p in files]
    except ValueError:
        return None
    out, prev = [], -1
    for t in times:
        ms = max(int(round((t - times[0]) * 1000)), prev + 1)  # VIDEO mode needs strictly increasing
        out.append(ms)
        prev = ms
    return out


def iter_frames(source, fps):
    """Yield (frame_idx, timestamp_ms, bgr_image) from a frame folder or video file."""
    if source.is_dir():
        files = sorted((p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS), key=natural_key)
        if not files:
            sys.exit(f"No image frames found in {source}")
        times = filename_times_ms(files) or [int(i * 1000 / fps) for i in range(len(files))]
        for i, path in enumerate(files):
            image = cv2.imread(str(path))
            if image is None:
                sys.exit(f"Could not read frame {path}")
            yield i, times[i], image
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            sys.exit(f"Could not open video {source}")
        video_fps = cap.get(cv2.CAP_PROP_FPS) or fps
        i = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            yield i, int(i * 1000 / video_fps), image
            i += 1
        cap.release()


def ensure_model(path):
    if not path.exists():
        if path.stem not in MODEL_URLS:
            sys.exit(f"Model {path} not found and has no known download URL")
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading pose model to {path}")
        tmp = path.with_suffix(path.suffix + ".part")  # an interrupted download must never look complete
        try:
            urllib.request.urlretrieve(MODEL_URLS[path.stem], tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def make_landmarker(model_path=DEFAULT_MODEL):
    """MediaPipe PoseLandmarker in VIDEO mode (tracking across frames), one pose; downloads the model if missing."""
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model(Path(model_path)))),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    return vision.PoseLandmarker.create_from_options(options)


def draw_skeleton(image, landmarks):
    h, w = image.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for conn in vision.PoseLandmarksConnections.POSE_LANDMARKS:
        cv2.line(image, points[conn.start], points[conn.end], (0, 255, 0), 2)
    for p in points:
        cv2.circle(image, p, 3, (0, 0, 255), -1)
    return image


def update_summary(path, name, total, detected, model):
    """Merge this run's counts into a JSON summary keyed by sequence name."""
    summary = json.loads(path.read_text()) if path.exists() else {"sequences": {}}
    summary["sequences"][name] = {
        "total_frames": total,
        "frames_with_pose": detected,
        "detection_rate_pct": round(100 * detected / total, 2) if total else 0.0,
    }
    seqs = summary["sequences"].values()
    all_total = sum(s["total_frames"] for s in seqs)
    all_detected = sum(s["frames_with_pose"] for s in seqs)
    summary["overall"] = {
        "total_frames": all_total,
        "frames_with_pose": all_detected,
        "detection_rate_pct": round(100 * all_detected / all_total, 2) if all_total else 0.0,
    }
    summary["mediapipe_version"] = mp.__version__
    summary["model"] = model.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="folder of image frames or a video file")
    parser.add_argument("--output", type=Path, required=True, help="landmark CSV to write")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="PoseLandmarker .task file")
    parser.add_argument("--fps", type=float, default=30.0, help="frame rate for frame folders (UR Fall: 30)")
    parser.add_argument("--summary", type=Path, help="JSON file to merge detection counts into")
    parser.add_argument("--overlay", type=Path, help="PNG to save with the skeleton drawn on one frame")
    parser.add_argument("--overlay-frame", type=int, help="frame_idx for --overlay (default: first detected)")
    parser.add_argument("--sample-csv", type=Path, help="also write rows for the first --sample-frames frames here")
    parser.add_argument("--sample-frames", type=int, default=100)
    args = parser.parse_args()

    total = detected = 0
    overlay_saved = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample_file = None
    if args.sample_csv:
        args.sample_csv.parent.mkdir(parents=True, exist_ok=True)
        sample_file = open(args.sample_csv, "w", newline="")
        sample_writer = csv.writer(sample_file)
        sample_writer.writerow(CSV_HEADER)

    frames_path = args.output.with_suffix(".frames.csv")
    with make_landmarker(args.model) as landmarker, \
            open(args.output, "w", newline="") as f, open(frames_path, "w", newline="") as ff:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        frames_writer = csv.writer(ff)
        frames_writer.writerow(["frame_idx", "timestamp_ms", "pose_detected"])
        for frame_idx, ts_ms, bgr in iter_frames(args.input, args.fps):
            total += 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
            frames_writer.writerow([frame_idx, ts_ms, int(bool(result.pose_landmarks))])
            if not result.pose_landmarks:
                continue
            detected += 1
            landmarks = result.pose_landmarks[0]
            world = result.pose_world_landmarks[0] if result.pose_world_landmarks else None
            rows = []
            for lm_id, lm in enumerate(landmarks):
                wx = wy = wz = ""
                if world:
                    w = world[lm_id]
                    wx, wy, wz = f"{w.x:.6f}", f"{w.y:.6f}", f"{w.z:.6f}"
                rows.append([frame_idx, lm_id, f"{lm.x:.6f}", f"{lm.y:.6f}", f"{lm.z:.6f}",
                             f"{lm.visibility:.6f}", wx, wy, wz])
            writer.writerows(rows)
            if sample_file and frame_idx < args.sample_frames:
                sample_writer.writerows(rows)
            if args.overlay and not overlay_saved and args.overlay_frame in (None, frame_idx):
                args.overlay.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.overlay), draw_skeleton(bgr.copy(), landmarks))
                overlay_saved = True

    if sample_file:
        sample_file.close()
    if args.overlay and not overlay_saved:
        print(f"Warning: no pose detected on the requested overlay frame; {args.overlay} not written")
    if args.summary:
        update_summary(args.summary, args.input.stem, total, detected, args.model)

    rate = 100 * detected / total if total else 0.0
    print(f"{args.input.name}: {detected}/{total} frames with pose ({rate:.1f}%) -> {args.output}")


if __name__ == "__main__":
    main()
