#!/usr/bin/env bash
# OakInk2 数据预处理编排器（本机开发机用）：按依赖顺序 P1→P2→P3a→P3b→P3c→P4→P5。
# 全部子步骤幂等（已产出自动跳过）——中断/被杀后重跑本脚本即断点续跑。
# 共机共享：GPU 通过环境变量挑空闲卡；CPU worker 数可调。
# 用法: GPU_LIST_CAP=7 GPU_LIST_MC="2 3 6 7" GPU_LIST_DC="2 3 6 7" \
#       nohup bash scripts/oakink2/run_preprocess_all.sh > logs/preprocess_all.log 2>&1 &
set -e
cd "$(dirname "$0")/../.."

GPU_LIST_CAP=${GPU_LIST_CAP:-"2,3,6,7"}   # caption 使用的卡（逗号分隔）；进程数 = 卡数
NGPU_CAP=${NGPU_CAP:-4}
GPU_LIST_MC=${GPU_LIST_MC:-"2 3 6 7"}
GPU_LIST_DC=${GPU_LIST_DC:-"2 3 6 7"}
NS_MC=${NS_MC:-4}
NS_DC=${NS_DC:-4}
NS_LAT=${NS_LAT:-4}
WORKERS_CLIP=${WORKERS_CLIP:-24}
WORKERS_HS=${WORKERS_HS:-12}
PY_PAM=python

export HF_HOME=${HF_HOME:-$(pwd)/ckpts/eval_cache}
# (internal proxy setup removed for the public release)
mkdir -p logs

wait_proc() {  # 等待某进程结束（避免与已在跑的同类任务并发写同一产物）
  local pat="$1" name="$2"
  if pgrep -f "$pat" >/dev/null 2>&1; then
    echo "[wait] $name 已在运行，等待其结束..."
    while pgrep -f "$pat" >/dev/null 2>&1; do sleep 60; done
  fi
}

echo "=========== P1 clips（全量 5000，val 段优先；若已在跑先等待） ==========="
wait_proc "oakink2_clips_gen" "P1 clips"
bash scripts/oakink2/run_clips_oakink2.sh "$WORKERS_CLIP" 0 0

echo "=========== P2 caption（LLaVA，GPU $GPU_LIST_CAP 共 $NGPU_CAP 卡；首次需下载 ~14GB 模型） ==========="
wait_proc "description_extract" "P2 caption"
PYTHON=$PY_PAM CUDA_VISIBLE_DEVICES=$GPU_LIST_CAP \
  bash scripts/oakink2/run_caption_oakink2.sh "$NGPU_CAP" 0 0

echo "=========== P3a seg/hand 条件（CPU 多进程） ==========="
wait_proc "gen_hand_seg_oakink2" "P3a hand_seg"
bash scripts/oakink2/run_hand_seg_oakink2.sh data/oakink2_cond "$WORKERS_HS" 0

echo "=========== P3b mesh_color 控制流渲染（hamer3 + EGL，GPU $GPU_LIST_MC） ==========="
wait_proc "oakink2_mesh_color_gen" "P3b mesh_color"
bash scripts/oakink2/run_mesh_color_oakink2.sh "$NS_MC" "$GPU_LIST_MC"

echo "=========== P3c depth（DepthCrafter，GPU $GPU_LIST_DC；仅 E4 需要） ==========="
wait_proc "dexycb_depthcrafter" "P3c depth"
GPU_LIST="$GPU_LIST_DC" bash scripts/oakink2/run_depth_oakink2.sh "$NS_DC"

echo "=========== P4 val GT labels（hamer3，MANO FK；若已在跑先等待） ==========="
wait_proc "gen_oakink2_val_labels" "P4 kpts"
bash scripts/oakink2/run_kpts_oakink2.sh

echo "=========== P5 全流 latents 编码（PAM 环境，GPU $GPU_LIST_DC） ==========="
wait_proc "encode_oakink2_latents" "P5 latents"
GPU_LIST="$GPU_LIST_DC" bash scripts/oakink2/run_latents_oakink2.sh "$NS_LAT"

echo "=========== filelist（train 3000 + val 列） ==========="
$PY_PAM appearance_gen/utils/gen_oakink2_filelists.py --train_smoke 8

echo "PREPROCESS ALL DONE"
echo "下一步（人工确认后）: E4 推理冒烟 NUM_SAMPLES=8 bash scripts/oakink2/run_infer_oakink2_official.sh 4"
echo "                     E5 冒烟     bash scripts/oakink2/train_oakink2_correspondence_smoke.sh"
