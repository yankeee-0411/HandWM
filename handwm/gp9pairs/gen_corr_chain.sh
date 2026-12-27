#!/usr/bin/env bash
# grasp_pairs9 对 5/7/9/11: 我方模型(orig ckpt)链式生成, GPU 2,3
set -e
cd "$(dirname "$0")/.."
PY=python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=${GPUS:-2,3}
$PY appearance_gen/utils/run_sim_ff10_chains.py \
  --plan gp9pairs/window_plan.json \
  --sim_root data/grasp_pairs_x/grasp_pairs9/cases \
  --cond_root gp9pairs/conditions --video_out_root gp9pairs/videos \
  --eval_root eval_res/gt52pairs9_corr_chain \
  --transformer_path exps/20260915_160126_dexycb_correspondence_orig/checkpoint-8000/transformer \
  --model_path ckpts/CogVideoX-5b-I2V \
  --gpus "$GPUS" --seed 42 \
  --cases \
    20200813-subject-02_20200813_150308_f42_lift \
    20200813-subject-02_20200813_150308_f42_lift_d0_2.0000mm \
    20200709-subject-01_20200709_143747_f54_lift_centered \
    20200709-subject-01_20200709_143747_f54_lift_centered_d1_5.0000mm \
    20201015-subject-09_20201015_144651_f42_lift \
    20201015-subject-09_20201015_144651_f42_lift_d0_5.0000mm \
    20200709-subject-01_20200709_145446_f36_lift \
    20200709-subject-01_20200709_145446_f36_lift_d0_5.0000mm
