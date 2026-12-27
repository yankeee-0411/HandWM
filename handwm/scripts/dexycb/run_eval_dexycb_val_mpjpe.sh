#!/usr/bin/env bash
# 多卡并行跑 DexYCB val MPJPE 评测：HaMeR(GT bbox, 无 ViTPose) 从生成视频估 3D 手关节，
# 与 GT joint_3d 根对齐算平均误差（分片） -> 汇总。
# 用法: bash scripts/dexycb/run_eval_dexycb_val_mpjpe.sh [NUM_SHARDS]
#   NUM_SHARDS 默认 8。GPU 基号默认 0，可用 GPU_BASE 覆盖。
#   EVAL_DIR 默认 eval_res/demo_dexycb_val（以 generated/ 索引为准，推理没跑完也能评已生成的部分）。
#   结果写到 {EVAL_DIR}/metrics_mpjpe/ 与 {EVAL_DIR}/metrics_mpjpe.json，不影响其他口径。
# 断点续跑：每样本一个 JSON（{EVAL_DIR}/metrics_mpjpe/shard_i/），存在即跳过。
# 依赖（hamer3 env，与 PAM env 不同）：../hamer（ckpt 在其 _DATA/ 下，
#   脚本内部加载时临时 chdir 到 hamer repo 处理相对路径）。
set -e
NUM_SHARDS=${1:-8}
GPU_BASE=${GPU_BASE:-0}
EVAL_DIR=${EVAL_DIR:-eval_res/demo_dexycb_val}
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/../.."
mkdir -p logs
PID_FILE=${PID_FILE:-logs/eval_val_mpjpe.pids}
echo $$ > "$PID_FILE"   # 主控进程 pid；分片 pid 追加在下面
trap 'rm -f "$PID_FILE"' EXIT
echo "启动 $NUM_SHARDS 个 MPJPE 评测分片 (GPU ${GPU_BASE}..$((GPU_BASE+NUM_SHARDS-1)))"
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu=$((GPU_BASE+i))
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON testing/evaluate_mpjpe_dexycb.py \
    --eval_dir $EVAL_DIR \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > logs/eval_val_mpjpe_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "${PIDS[-1]}" >> "$PID_FILE"
  echo "  shard $i -> GPU $gpu (pid ${PIDS[-1]})"
done
echo "等待所有分片完成..."
for pid in "${PIDS[@]}"; do wait "$pid"; echo "  pid $pid done (rc=$?)"; done

echo "汇总 per-sample MPJPE..."
CUDA_VISIBLE_DEVICES=$GPU_BASE $PYTHON testing/evaluate_mpjpe_dexycb.py \
  --eval_dir $EVAL_DIR --aggregate >> logs/eval_val_mpjpe_shard_0.log 2>&1

echo "全部完成。结果: $EVAL_DIR/metrics_mpjpe.json  各分片日志: logs/eval_val_mpjpe_shard_*.log"
# 停止整组: kill -TERM $(cat logs/eval_val_mpjpe.pids)（按 PID_FILE 逐个 kill，主控随之退出）
