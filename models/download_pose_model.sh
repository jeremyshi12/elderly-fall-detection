#!/usr/bin/env bash
# Downloads a MediaPipe Pose Landmarker model used by src/extract_pose.py.
# Official links from https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
# Usage: ./models/download_pose_model.sh [full|lite]   (default: full)
# The .task files are gitignored; run this script (from anywhere) to fetch them.
set -euo pipefail
variant="${1:-full}"
case "$variant" in
  full|lite) ;;
  *) echo "Usage: $0 [full|lite]" >&2; exit 1 ;;
esac
cd "$(dirname "$0")"
name="pose_landmarker_${variant}"
curl -sSL -o "${name}.task" \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/${name}/float16/latest/${name}.task"
ls -l "${name}.task"
