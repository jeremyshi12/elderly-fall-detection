# AI attribution: This script was written with Claude Code (Anthropic), based on
# task instructions from the project author. Reviewed and run by the author.
# See ATTRIBUTION.md.
"""Download all 70 UR Fall camera-0 RGB sequences and extract pose from each.

30 falls (fall-01..30) + 40 ADL (adl-01..40), from
http://fenix.ur.edu.pl/~mkepski/ds/uf.html. Frames are unzipped to
data/urfall/<seq>/ and kept; landmarks go to data/pose/urfall/<seq>.csv with a
.frames.csv sidecar. Resumable: sequences with a .done marker are skipped.

Example:
    python src/fetch_urfall.py --workers 2
"""

import argparse
import csv
import datetime
import json
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRAMES_DIR = ROOT / "data" / "urfall"
POSE_DIR = ROOT / "data" / "pose" / "urfall"
URL = "https://fenix.ur.edu.pl/~mkepski/ds/data/{}.zip"
SEQUENCES = [f"fall-{i:02d}-cam0-rgb" for i in range(1, 31)] + [f"adl-{i:02d}-cam0-rgb" for i in range(1, 41)]


def process(seq):
    out_csv = POSE_DIR / f"{seq}.csv"
    done = out_csv.with_suffix(".done")
    if done.exists():
        return "skipped"
    frames = FRAMES_DIR / seq
    if not frames.is_dir() or not any(frames.iterdir()):
        zip_path = FRAMES_DIR / f"{seq}.zip"
        subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "-o", str(zip_path), URL.format(seq)], check=True)
        with zipfile.ZipFile(zip_path) as z:
            if z.testzip() is not None:
                raise RuntimeError(f"corrupt zip {zip_path}")
            z.extractall(FRAMES_DIR)
        zip_path.unlink()
    result = subprocess.run([sys.executable, str(ROOT / "src" / "extract_pose.py"), str(frames),
                             "--output", str(out_csv), "--fps", "30"], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"FAILED pose {seq}: {result.stderr.strip()[-300:]}", flush=True)
        return "failed"
    with open(out_csv.with_suffix(".frames.csv")) as f:
        flags = [int(r["pose_detected"]) for r in csv.DictReader(f)]
    done.write_text(json.dumps({"sequence": seq, "frames": len(flags), "frames_with_pose": sum(flags)}) + "\n")
    print(f"{datetime.datetime.now():%H:%M:%S} done {seq}: {sum(flags)}/{len(flags)}", flush=True)
    return "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    POSE_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(process, SEQUENCES))
    print({k: results.count(k) for k in sorted(set(results))})


if __name__ == "__main__":
    main()
