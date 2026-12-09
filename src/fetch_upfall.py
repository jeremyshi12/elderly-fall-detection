# AI attribution: Initial implementation generated with Claude Code; the
# download/quota handling was debugged and rewritten by Jeremy Shi. Later
# changes: retry defaults without --stop-at; explicit failure path when curl
# produces no file. See ATTRIBUTION.md.
"""Download UP-Fall Camera 1 trial-1 zips one by one and extract pose from each.

For each trial: download zip -> integrity check -> unzip frames -> run
src/extract_pose.py (Full model) -> delete zip and frames. Only the landmark
CSV, its .frames.csv sidecar, and a .done marker are kept, in data/pose/upfall/.
Resumable: trials with a .done marker are skipped, so the script can be rerun.
Google Drive enforces a per-file download quota ("Too many users have viewed or
downloaded this file recently", can last up to 24 h). Trials that hit it are
deferred and retried in later passes, every --retry-minutes, until all trials are
downloaded (or until --stop-at, if given).
After 3 quota hits in a row a pass stops requesting files, to respect the limit.

Order (project plan): all falls (A1-A5), then A11 + A9, then A6/A7/A8/A10.
Trials are listed in docs/upfall_measured_sizes.csv (Drive IDs from the
official UP-Fall site, https://sites.google.com/up.edu.mx/har-up/).

Example:
    python src/fetch_upfall.py --workers 3 --retry-workers 2 --retry-minutes 10
"""

import argparse
import csv
import datetime
import json
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "docs" / "upfall_measured_sizes.csv"
RAW_DIR = ROOT / "data" / "upfall_raw"
POSE_DIR = ROOT / "data" / "pose" / "upfall"
LOG = RAW_DIR / "fetch.log"
ORDER = [[1, 2, 3, 4, 5], [11, 9], [6, 7, 8, 10]]
DRIVE_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
log_lock = threading.Lock()
quota_streak = 0  # consecutive quota hits in the current pass
QUOTA_STREAK_LIMIT = 3  # then skip the rest of the pass instead of requesting every file


def log(msg):
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}"
    with log_lock:
        print(line, flush=True)
        with open(LOG, "a") as f:
            f.write(line + "\n")


def load_trials(camera, trial):
    with open(MANIFEST) as f:
        rows = [r for r in csv.DictReader(f) if r["camera"] == camera and int(r["trial"]) == trial]
    rank = {a: i for i, group in enumerate(ORDER) for a in group}
    return sorted(rows, key=lambda r: (rank[int(r["activity"])], int(r["activity"]), int(r["subject"])))


def size_ok(path, row):
    size, expected = path.stat().st_size, int(row["size_bytes"])
    # Exact sizes must match; sizes Drive only reported rounded (e.g. "553M", binary MiB) get 1% slack.
    return size == expected if row["size_exact"] == "1" else abs(size - expected) <= 0.01 * expected


def download(row, dest):
    """Return "ok", "quota" (Drive per-file quota hit, try again later) or "failed"."""
    for attempt in range(1, 4):
        subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "-C", "-", "-o", str(dest),
                        DRIVE_URL.format(row["drive_id"])], check=False)
        size = dest.stat().st_size if dest.exists() else 0
        if size and size_ok(dest, row) and zipfile.is_zipfile(dest):
            with zipfile.ZipFile(dest) as z:
                if z.testzip() is None:
                    return "ok"
        quota = 0 < size < 100_000 and "Quota exceeded" in dest.read_text(errors="ignore")
        dest.unlink(missing_ok=True)  # an HTML error page or a corrupt file cannot be resumed
        if quota:
            return "quota"
        log(f"retry {attempt} {row['file_name']}: got {size} bytes, expected ~{row['size_bytes']}"
            + (" (curl produced no file)" if not size else ""))
        time.sleep(30 * attempt)
    return "failed"


def process(row, stop_at):
    global quota_streak
    name = f"S{int(row['subject']):02d}A{int(row['activity']):02d}T{int(row['trial'])}C1"
    out_csv = POSE_DIR / f"{name}.csv"
    done = out_csv.with_suffix(".done")
    if done.exists():
        return "skipped"
    if stop_at and datetime.datetime.now() >= stop_at:
        return "time-gated"
    if quota_streak >= QUOTA_STREAK_LIMIT:
        return "deferred"  # Drive is throttling; do not keep requesting files this pass
    zip_path = RAW_DIR / f"{name}.zip"
    frames_dir = RAW_DIR / f"{name}_frames"
    t0 = time.time()
    status = download(row, zip_path)
    with log_lock:
        quota_streak = quota_streak + 1 if status == "quota" else 0
    if status == "quota":
        log(f"deferred {name}: Drive download quota exceeded for this file")
        return "deferred"
    if status == "failed":
        log(f"FAILED download {row['file_name']}")
        return "failed"
    shutil.rmtree(frames_dir, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(frames_dir)
    result = subprocess.run([sys.executable, str(ROOT / "src" / "extract_pose.py"), str(frames_dir),
                             "--output", str(out_csv)], capture_output=True, text=True)
    if result.returncode != 0:
        log(f"FAILED pose {name}: {result.stderr.strip()[-300:]}")
        return "failed"
    with open(out_csv.with_suffix(".frames.csv")) as f:
        flags = [int(r["pose_detected"]) for r in csv.DictReader(f)]
    info = {"file_name": row["file_name"], "subject": int(row["subject"]), "activity": int(row["activity"]),
            "trial": int(row["trial"]), "zip_bytes": zip_path.stat().st_size,
            "frames": len(flags), "frames_with_pose": sum(flags)}
    done.write_text(json.dumps(info) + "\n")
    zip_path.unlink()
    shutil.rmtree(frames_dir)
    log(f"done {name}: {sum(flags)}/{len(flags)} frames with pose, "
        f"{info['zip_bytes'] / 1e6:.0f} MB, {time.time() - t0:.0f}s")
    return "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="Camera1")
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--stop-at", type=datetime.datetime.fromisoformat,
                        help="local time after which no new trial is started")
    parser.add_argument("--retry-workers", type=int, default=1, help="workers for passes after the first")
    parser.add_argument("--retry-minutes", type=float, default=30,
                        help="wait between passes over quota-deferred trials")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    POSE_DIR.mkdir(parents=True, exist_ok=True)
    trials = load_trials(args.camera, args.trial)
    log(f"start: {len(trials)} trials ({args.camera}, trial {args.trial}), workers={args.workers}")
    global quota_streak
    pending, n_pass = trials, 1
    while True:
        quota_streak = 0
        with ThreadPoolExecutor(args.workers if n_pass == 1 else args.retry_workers) as ex:
            results = list(ex.map(lambda r: process(r, args.stop_at), pending))
        counts = {k: results.count(k) for k in sorted(set(results))}
        log(f"pass {n_pass} finished: {counts}")
        pending = [r for r, res in zip(pending, results) if res in ("deferred", "failed")]
        resume_at = datetime.datetime.now() + datetime.timedelta(minutes=args.retry_minutes)
        if not pending or (args.stop_at and resume_at >= args.stop_at):
            break
        log(f"{len(pending)} trials pending; next pass at {resume_at:%H:%M}")
        time.sleep(args.retry_minutes * 60)
        n_pass += 1
    done = len(list(POSE_DIR.glob("*.done")))
    log(f"stopped: {done}/{len(trials)} trials extracted; pending: {[r['file_name'] for r in pending]}")


if __name__ == "__main__":
    main()
