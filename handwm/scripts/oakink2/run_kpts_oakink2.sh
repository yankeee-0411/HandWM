#!/usr/bin/env bash
# P4: GT 关键点 —— val 1600 的 DexYCB 兼容 labels npz（手部指标 + 双手 MPJPE 的 GT 提供器）。
# hamer3 环境（MANO FK）。已存在最后帧 npz 的单位自动跳过。
# 用法: bash scripts/oakink2/run_kpts_oakink2.sh [LIMIT]
set -e
LIMIT=${1:-0}
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/../.."
mkdir -p logs
ARGS=""
[ "$LIMIT" != "0" ] && ARGS="--limit $LIMIT"
$PYTHON appearance_gen/utils/gen_oakink2_val_labels.py $ARGS 2>&1 | tee logs/kpts_oakink2.log
