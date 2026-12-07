#!/usr/bin/env bash
# Downloads the MediaPipe Pose Landmarker (Lite) model used by src/extract_pose.py.
# Official link from https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
# The .task file is gitignored; run this script (from anywhere) to fetch it.
set -euo pipefail
cd "$(dirname "$0")"
curl -sSL -o pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
ls -l pose_landmarker_lite.task
