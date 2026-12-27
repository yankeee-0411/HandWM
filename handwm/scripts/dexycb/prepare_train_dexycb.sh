#!/usr/bin/env bash
# DexYCB data preparation, CPU part:
#   1. color_*.jpg -> data/dexycb_videos/{key}/video.mp4 for all 8,000 clips (train + val; resumable)
#   2. train filelist (data/dexycb_train_filelist)
# Usage: bash scripts/dexycb/prepare_train_dexycb.sh [NUM_WORKERS] [extra args for gen_train_filelist_dexycb.py]
#   HandWM only:   bash scripts/dexycb/prepare_train_dexycb.sh 16 --allow_missing_depth
#   PAM baseline:  run this script, then run_depth_dexycb.sh, then rerun this script
#                  (without the flag, step 2 needs the DepthCrafter depth and exits if there is none)
set -e
cd "$(dirname "$0")/../.."
NPROC=${1:-16}
PYTHON=${PYTHON:-python}

echo "== [1/2] videos (x${NPROC}) =="
$PYTHON appearance_gen/utils/dexycb_to_videos.py --split all --num_workers "$NPROC"

echo "== [2/2] train filelist =="
$PYTHON appearance_gen/utils/gen_train_filelist_dexycb.py "${@:2}"
