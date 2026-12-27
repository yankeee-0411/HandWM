#!/usr/bin/env bash
# E4/E5 共用: OakInk2 全套指标（对齐 DexYCB 协议）。
# gt 装配（E4 缺 gt/ 时自动从单位视频补） -> 全图 LPIPS/SSIM/PSNR/MF + FVD -> 手部 LPIPS/SSIM/PSNR +
# FID_hand -> MPJPE（hamer3 环境单独跑）。
# 用法: EVAL_DIR=eval_res/oakink2_official bash scripts/oakink2/run_eval_full_suite_oakink2.sh [NUM_SHARDS]
#   选卡: GPUS=0,1,4,7（逗号分隔，与 NUM_SHARDS 等长）；缺省 GPU_BASE 起连续 NUM_SHARDS 张。
#   前置: generated/ 已生成（run_infer_oakink2_official.sh 或 run_infer_oakink2_val.sh）。
#   全图/FVD 消费 eval_dir/{generated,gt}/；手部三项用 --labels_file/--videos_file 指向 OakInk2 GT 提供器。
set -e
NUM_SHARDS=${1:-8}
EVAL_DIR=${EVAL_DIR:?需要 EVAL_DIR=<含 generated/ 的评测目录>}
FL=data/oakink2_val_filelist
PYTHON=${PYTHON:-python}
# GPUS: 逗号分隔物理卡号（如 GPUS=0,1,4,7，须与 NUM_SHARDS 等长）；缺省 = GPU_BASE 起连续 NUM_SHARDS 张
GPU_BASE=${GPU_BASE:-0}
if [ -n "${GPUS:-}" ]; then
  IFS=',' read -ra GPUS_ARR <<< "$GPUS"
else
  GPUS_ARR=($(seq $GPU_BASE $((GPU_BASE+NUM_SHARDS-1))))
fi

cd "$(dirname "$0")/../.."
export TORCH_HOME=${TORCH_HOME:-$(pwd)/ckpts/eval_cache/torch_hub}
export HF_HOME=${HF_HOME:-$(pwd)/ckpts/eval_cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
mkdir -p "$EVAL_DIR/logs"

echo "=========== 0/5 装配 gt/（E4 comb 推理不产 gt/；已存在则跳过） ==========="
if [ ! -d "$EVAL_DIR/gt" ] || [ -z "$(ls -A "$EVAL_DIR/gt" 2>/dev/null)" ]; then
  mkdir -p "$EVAL_DIR/gt"
  python3 - "$FL/gt_videos.txt" "$EVAL_DIR" <<'EOF'
import os, sys
lines = [l.strip() for l in open(sys.argv[1]) if l.strip()]
gt_dir = os.path.join(sys.argv[2], "gt")
for i, src in enumerate(lines):
    dst = os.path.join(gt_dir, "gt_{:04d}.mp4".format(i))
    if not os.path.exists(dst):
        os.symlink(os.path.abspath(src), dst)
print("gt/ 装配完成:", len(lines))
EOF
else
  echo "gt/ 已存在，跳过装配"
fi

echo "=========== 1/4 全图 LPIPS/SSIM/PSNR/MF ==========="
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  CUDA_VISIBLE_DEVICES=${GPUS_ARR[$i]} $PYTHON testing/evaluate_metrics_dexycb.py \
    --eval_dir "$EVAL_DIR" \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > "$EVAL_DIR/logs/metrics_shard_${i}.log" 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU ${GPUS_ARR[$i]} (pid ${PIDS[-1]})"
done
for pid in "${PIDS[@]}"; do wait "$pid"; echo "  pid $pid done (rc=$?)"; done
CUDA_VISIBLE_DEVICES=${GPUS_ARR[0]} $PYTHON testing/evaluate_metrics_dexycb.py \
  --eval_dir "$EVAL_DIR" --aggregate 2>&1 | tee "$EVAL_DIR/logs/metrics.log"

echo "=========== 2/4 FVD（写 metrics.json 的 fvd 字段） ==========="
CUDA_VISIBLE_DEVICES=${GPUS_ARR[0]} $PYTHON testing/evaluate_fvd_dexycb.py \
  --eval_dir "$EVAL_DIR" 2>&1 | tee "$EVAL_DIR/logs/fvd.log"

echo "=========== 3/4 手部 LPIPS/SSIM/PSNR + FID_hand ==========="
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  CUDA_VISIBLE_DEVICES=${GPUS_ARR[$i]} $PYTHON testing/evaluate_metrics_dexycb_hand.py \
    --eval_dir "$EVAL_DIR" \
    --labels_file $FL/labels.txt \
    --videos_file $FL/gt_videos.txt \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > "$EVAL_DIR/logs/metrics_hand_shard_${i}.log" 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU ${GPUS_ARR[$i]} (pid ${PIDS[-1]})"
done
for pid in "${PIDS[@]}"; do wait "$pid"; echo "  pid $pid done (rc=$?)"; done
CUDA_VISIBLE_DEVICES=${GPUS_ARR[0]} $PYTHON testing/evaluate_metrics_dexycb_hand.py \
  --eval_dir "$EVAL_DIR" --aggregate 2>&1 | tee "$EVAL_DIR/logs/metrics_hand.log"
CUDA_VISIBLE_DEVICES=${GPUS_ARR[0]} $PYTHON testing/evaluate_fid_dexycb_hand.py \
  --eval_dir "$EVAL_DIR" \
  --labels_file $FL/labels.txt \
  --videos_file $FL/gt_videos.txt 2>&1 | tee "$EVAL_DIR/logs/fid_hand.log"
# the run above only writes shard statistics; --aggregate computes the FID and updates metrics.json
$PYTHON testing/evaluate_fid_dexycb_hand.py --eval_dir "$EVAL_DIR" --aggregate 2>&1 | tee -a "$EVAL_DIR/logs/fid_hand.log"

echo "=========== 5/5 MPJPE（hamer3 环境，多卡分片 + 汇总） ==========="
if [ -n "${HPY:-}" ]; then   # HPY = python of the hamer3 env
  PIDS=()
  for i in $(seq 0 $((NUM_SHARDS-1))); do
    CUDA_VISIBLE_DEVICES=${GPUS_ARR[$i]} "$HPY" \
      testing/evaluate_mpjpe_oakink2.py \
      --eval_dir "$EVAL_DIR" \
      --labels_file $FL/labels.txt \
      --videos_file $FL/gt_videos.txt \
      --shard_idx $i --num_shards $NUM_SHARDS \
      > "$EVAL_DIR/logs/mpjpe_shard_${i}.log" 2>&1 &
    PIDS+=($!)
    echo "  shard $i -> GPU ${GPUS_ARR[$i]} (pid ${PIDS[-1]})"
  done
  for pid in "${PIDS[@]}"; do wait "$pid"; echo "  pid $pid done (rc=$?)"; done
  CUDA_VISIBLE_DEVICES=${GPUS_ARR[0]} "$HPY" testing/evaluate_mpjpe_oakink2.py --aggregate --eval_dir "$EVAL_DIR"
else
  echo "[skip] MPJPE: set HPY=/path/to/envs/hamer3/bin/python and rerun (finished samples are skipped)"
fi

echo "=========== summary ==========="
for f in metrics.json metrics_hand.json metrics_mpjpe.json; do
  [ -f "$EVAL_DIR/$f" ] && echo "--- $EVAL_DIR/$f" && cat "$EVAL_DIR/$f" && echo
done
echo "全部完成: $EVAL_DIR"
