#!/usr/bin/env bash
# One-shot preparation of the deblur mixed training sets (run on the training machine): score the hand NR-IQA quality gap before/after deblur over the train split (3-GPU sharding, resumable), rank by dz_joint (joint MUSIQ+MANIQA z-gap, descending), then build data/dexycb_train_latents_deblur_mix2560 (top-2560 use deblur latents, the rest original) and data/dexycb_train_latents_deblur_orig (all original, the control set), run a coverage check, and rank the same gap on the val split (top-640, the mix GT reference used at eval time).
# Once the artifacts are ready, launch the training snapshots in scripts/snapshots/.
# Usage: bash scripts/snapshots/prepare_deblur_mix_datasets.sh [GPU_LIST]   (GPU_LIST defaults to "4 5 6", one shard process per GPU, small memory footprint)
set -e
GPU_LIST=(${1:-4 5 6})   # scoring GPUs (edit here; one shard per GPU)
NUM_SHARDS=${#GPU_LIST[@]}
TOP_N=${TOP_N:-2560}

export TORCH_HOME=${TORCH_HOME:-$(pwd)/ckpts/eval_cache/torch_hub}
export HF_HOME=${HF_HOME:-$(pwd)/ckpts/eval_cache/hf}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

PYSCORE=${PYTHON:-python}     # pyiqa/torch
PYGEN=${PYTHON:-python}    # stdlib only
cd "$(dirname "$0")/../.."
mkdir -p logs

echo "=== 1/4 scoring ($NUM_SHARDS shards: ${GPU_LIST[*]}, resumable) ==="
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu=${GPU_LIST[$i]}
  CUDA_VISIBLE_DEVICES=$gpu $PYSCORE appearance_gen/utils/rank_deblur_gap_train.py \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > logs/deblur_gap_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU $gpu (pid ${PIDS[-1]})"
done
for pid in "${PIDS[@]}"; do wait "$pid"; done
for i in $(seq 0 $((NUM_SHARDS-1))); do
  echo "  shard $i: $(grep -c 'error' logs/deblur_gap_shard_${i}.log || true) errors (see the log for details)"
done

echo "=== 2/4 ranking (dz_joint descending) ==="
$PYSCORE appearance_gen/utils/rank_deblur_gap_train.py --rank_only

echo "=== 3/5 generating mixed/all-original filelists (top-$TOP_N) ==="
$PYGEN appearance_gen/utils/gen_mixed_deblur_filelists.py --top $TOP_N

echo "=== 4/5 val-split deblur gap ranking (the mix GT reference for eval, same-ratio top-640) ==="
if [ -f data/deblur_gap_val/ranking.csv ]; then
  echo "  data/deblur_gap_val/ranking.csv already exists (from a previous NRIQA run), skipping scoring"
else
  for i in $(seq 0 $((NUM_SHARDS-1))); do
    gpu=${GPU_LIST[$i]}
    CUDA_VISIBLE_DEVICES=$gpu $PYSCORE appearance_gen/utils/rank_deblur_gap_train.py \
      --split val --shard_idx $i --num_shards $NUM_SHARDS \
      > logs/deblur_gap_val_shard_${i}.log 2>&1 &
    PIDS2+=($!)
  done
  for pid in "${PIDS2[@]}"; do wait "$pid"; done
  $PYSCORE appearance_gen/utils/rank_deblur_gap_train.py --split val --rank_only
fi

echo "=== 5/5 final check ==="
$PYGEN appearance_gen/utils/gen_mixed_deblur_filelists.py --check --top $TOP_N
for d in data/dexycb_train_latents_deblur_mix2560 data/dexycb_train_latents_deblur_orig; do
  echo "$d: $(ls $d/train_filelist/*.txt | wc -l) columns x $(wc -l < $d/train_filelist/videos.txt) rows"
done
echo "Done. Launch training:"
echo "  bash scripts/snapshots/train_dexycb_correspondence_orig.sh        # ours, all-original targets (main model)"
echo "  (see scripts/snapshots/ for the paper ablation variants)"
