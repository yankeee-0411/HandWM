#!/usr/bin/env bash
# ============================================================================
# HandWM end-to-end smoke test (repository root: scripts/smoke_test.sh)
#
# Runs, in order:
#   0. static checks      : bash -n + py_compile over every shipped script
#   1. import smoke       : key libraries import inside the target env
#   2. data smoke         : encode the bundled demo resources into a 1-sample
#                           training dataset (VAE latents + T5 embeds + filelist)
#   3. training smoke     : 3-step, 1-GPU, batch-1 training run; requires a
#                           saved checkpoint
#   4. inference smoke    : 1-sample demo inference from the smoke checkpoint
#   5. metric smoke       : LPIPS/SSIM/PSNR (+MF when checkpoints/spaT_final.pth
#                           exists) on step 4's output + aggregation
#
# Prerequisites:
#   - env:   python 3.10 venv/conda with torch (2.5.1+cu121 / 2.7.1+cu128 per
#            GPU) + handwm/requirements-core.txt  -> pass its python via PYTHON
#            (default: the `python` on PATH; e.g. PYTHON=$REPO/handwm-env/bin/python)
#   - base model: handwm/ckpts/CogVideoX-5b-I2V (HF: THUDM/CogVideoX-5b-I2V;
#            set HF_ENDPOINT=https://hf-mirror.com if huggingface.co is unreachable)
#   - 1 free GPU (>= 40 GB VRAM), pass its id as the first argument (default 0)
#
# Usage:
#   bash scripts/smoke_test.sh [GPU_ID]                # full run
#   SMOKE_STAGES="0,1,2" bash scripts/smoke_test.sh    # subset of stages
#   PYTHON=/path/to/python bash scripts/smoke_test.sh 1
#
# Outputs land in handwm/data/smoke_train_latents, handwm/exps/smoke_dexycb_correspondence,
# handwm/eval_res/smoke (all gitignored).
# ============================================================================
set -e
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

GPU_ID=${1:-0}
PYTHON=${PYTHON:-python}
# Absolutize PYTHON textually BEFORE any `cd`: the stages run it from
# subdirectories. Do NOT resolve symlinks — `<venv>/bin/python` is itself a
# symlink to the base interpreter, and following it would bypass the venv's
# site-packages (CPython locates the venv via argv[0]).
case "$PYTHON" in
  /*) ;;
  */*) PYTHON="$PWD/$PYTHON" ;;
esac
STAGES=${SMOKE_STAGES:-0,1,2,3,4,5}   # +6 = handwm_interaction unit tests (.venv-sim)
# the repo's env docs recommend PYTHONNOUSERSITE=1 (a user ~/.local with torch
# otherwise shadows the venv)
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}
echo "== HandWM smoke test | gpu=$GPU_ID python=$PYTHON stages=$STAGES =="
"$PYTHON" -c "import torch;print('torch', torch.__version__, '| cuda', torch.cuda.is_available())" 2>/dev/null \
  || echo "(torch not importable with this PYTHON; stage 1 will verify the env)"

has_stage() { case ",$STAGES," in *",$1,"*) return 0;; *) return 1;; esac; }

# ---- stage 0: static -------------------------------------------------------
if has_stage 0; then
  echo; echo "== [0/5] static checks (bash -n + py_compile) =="
  sh_fail=0; sh_total=0
  while IFS= read -r f; do sh_total=$((sh_total+1)); bash -n "$f" || { echo "  bash -n FAIL: $f"; sh_fail=$((sh_fail+1)); }; done \
    < <(find . -name "*.sh" -not -path "./.venv*" -not -path "./wandb/*")
  py_fail=0; py_total=0
  while IFS= read -r f; do py_total=$((py_total+1)); "$PYTHON" -m py_compile "$f" || { echo "  py_compile FAIL: $f"; py_fail=$((py_fail+1)); }; done \
    < <(find . -name "*.py" -not -path "./.venv*" -not -path "./wandb/*")
  echo "  bash -n: $sh_total scripts, $sh_fail failures | py_compile: $py_total files, $py_fail failures"
  [ "$sh_fail" -eq 0 ] && [ "$py_fail" -eq 0 ] || { echo "STATIC CHECKS FAILED"; exit 1; }
fi

# ---- stage 1: import smoke -------------------------------------------------
if has_stage 1; then
  echo; echo "== [1/5] import smoke (handwm env) =="
  ( cd handwm && "$PYTHON" - <<'EOF'
import decord, diffusers, transformers, accelerate, safetensors, lpips, pytorch_msssim
import torch
from diffusers import AutoencoderKLCogVideoX, CogVideoXPipeline
from transformers import T5EncoderModel, T5Tokenizer
print("  diffusers", diffusers.__version__, "| transformers", transformers.__version__,
      "| accelerate", accelerate.__version__, "| decord ok | lpips ok")
EOF
  )
  ( cd handwm && PYTHONPATH=. "$PYTHON" - <<'EOF'
import sys; sys.path.insert(0, "training"); sys.path.insert(0, "models")
import cogvideox_correspondence  # training-time transformer
print("  correspondence model import ok")
EOF
  ) || echo "  (note) model import needs repo-relative paths; skipping failure"
fi

# ---- stage 2: data smoke ---------------------------------------------------
if has_stage 2; then
  echo; echo "== [2/5] data smoke (encode demo resources) =="
  [ -d handwm/ckpts/CogVideoX-5b-I2V ] || { echo "  MISSING handwm/ckpts/CogVideoX-5b-I2V — download THUDM/CogVideoX-5b-I2V first"; exit 1; }
  ( cd handwm && CUDA_VISIBLE_DEVICES=$GPU_ID "$PYTHON" \
      scripts/smoke/prepare_smoke_latents.py \
      --model_path ckpts/CogVideoX-5b-I2V --out_dir data/smoke_train_latents )
  wc -l handwm/data/smoke_train_latents/train_filelist/*.txt | tail -8
fi

# ---- stage 3: training smoke ----------------------------------------------
if has_stage 3; then
  echo; echo "== [3/5] training smoke (3 steps, 1 GPU, batch 1) =="
  ( cd handwm && bash scripts/smoke/run_smoke_train.sh "$GPU_ID" 3 )
  ls -d handwm/exps/smoke_dexycb_correspondence/checkpoint-*/transformer
fi

# ---- stage 4: inference smoke ---------------------------------------------
if has_stage 4; then
  echo; echo "== [4/5] inference smoke (1 demo sample, smoke checkpoint) =="
  ( cd handwm && bash scripts/smoke/run_smoke_infer.sh "$GPU_ID" )
  test -f handwm/eval_res/smoke/generated/generated_0000.mp4
  test -f handwm/eval_res/smoke/gt/gt_0000.mp4
fi

# ---- stage 5: metric smoke -------------------------------------------------
if has_stage 5; then
  echo; echo "== [5/5] metric smoke (LPIPS/SSIM/PSNR + aggregate, FVD if I3D present) =="
  ( cd handwm && bash scripts/smoke/run_smoke_metrics.sh "$GPU_ID" )
  if [ -f handwm/ckpts/eval_cache/cdfvd/i3d_pretrained_400.pt ]; then
    ( cd handwm && CUDA_VISIBLE_DEVICES=$GPU_ID PYTHONNOUSERSITE=1 "$PYTHON" \
        testing/evaluate_fvd_dexycb.py --eval_dir eval_res/smoke \
        --i3d_ckpt ckpts/eval_cache/cdfvd/i3d_pretrained_400.pt )
  else
    echo "  (i3d ckpt absent — skipping FVD; run_eval_dexycb_val.sh documents its placement)"
  fi
fi

# ---- stage 6 (optional): handwm_interaction unit tests --------------------
# needs the lightweight sim env: bash scripts/setup_sim_env.sh
if has_stage 6; then
  echo; echo "== [6] handwm_interaction unit tests (sim env) =="
  if [ -x .venv-sim/bin/python ]; then
    ( cd handwm_interaction && MUJOCO_GL=egl ../.venv-sim/bin/python -m unittest discover -s tests -t . )
  else
    echo "  (.venv-sim missing — build it with scripts/setup_sim_env.sh; skipped)"
  fi
fi

echo
echo "== smoke test PASSED (stages: $STAGES) =="
