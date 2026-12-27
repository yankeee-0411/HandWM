#!/usr/bin/env bash
# grasp_pairs9 对 5/7/9/11(005/007/009/011) 8 条轨迹(成功+失败) 控制流渲染
# hamer3 + EGL(需 __EGL_VENDOR_LIBRARY_FILENAMES 修复, 本机 PyOpenGL 走 mesa 默认 vendor 会失败)
set -e
cd "$(dirname "$0")/.."   # code/PAM
GP9=data/grasp_pairs_x/grasp_pairs9/cases
export MANO_MODEL_DIR=../hamer/_DATA/data
export DEX_YCB_DIR=data/dexycb
export EGL_DEVICE_ID=${EGL_DEVICE_ID:-2}
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export PYOPENGL_PLATFORM=egl
export HF_HUB_OFFLINE=1
python appearance_gen/utils/dexycb_sim_v2_cond_gen.py \
  --sim_root "$GP9" \
  --cond_root gp9pairs/conditions --video_out_root gp9pairs/videos \
  --win_plan_json gp9pairs/window_plan.json --cams 840412060917 \
  --cases \
    20200813-subject-02_20200813_150308_f42_lift \
    20200813-subject-02_20200813_150308_f42_lift_d0_2.0000mm \
    20200709-subject-01_20200709_143747_f54_lift_centered \
    20200709-subject-01_20200709_143747_f54_lift_centered_d1_5.0000mm \
    20201015-subject-09_20201015_144651_f42_lift \
    20201015-subject-09_20201015_144651_f42_lift_d0_5.0000mm \
    20200709-subject-01_20200709_145446_f36_lift \
    20200709-subject-01_20200709_145446_f36_lift_d0_5.0000mm
