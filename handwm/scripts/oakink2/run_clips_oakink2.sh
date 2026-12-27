#!/usr/bin/env bash
# P1: PNG -> 49 帧 video.mp4（848x480@15fps，5000 单位；val 2000 段优先，尽早解锁 E4）。
# 本机 CPU 多进程即可。幂等可重跑。
# 用法: bash scripts/oakink2/run_clips_oakink2.sh [NUM_WORKERS] [ONLY_VAL] [LIMIT]
#   ONLY_VAL=1 只做 val 段; LIMIT=N smoke
set -e
NUM_WORKERS=${1:-16}
ONLY_VAL=${2:-0}
LIMIT=${3:-0}
PYTHON=${PYTHON:-python3}

cd "$(dirname "$0")/../.."
mkdir -p logs
ARGS="--num_workers $NUM_WORKERS"
[ "$ONLY_VAL" = "1" ] && ARGS="$ARGS --only_val"
[ "$LIMIT" != "0" ] && ARGS="$ARGS --limit $LIMIT"
$PYTHON appearance_gen/utils/oakink2_clips_gen.py $ARGS 2>&1 | tee logs/clips_oakink2.log
