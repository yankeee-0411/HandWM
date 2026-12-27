# HandWM observation model

This directory is the observation-model codebase of **HandWM: Interactive Video
World Models with Explicit Hand-Object Dynamics**.
It is a fork of the [PAM](https://github.com/GasaiYU/PAM) (Gao et
al., CVPR 2026) repository.

Start from the repository root (`../README.md`) for the overview and weight
acquisition, and `../REPRODUCE.md` for the per-experiment reproduction guide.
Everything below assumes `bash` run from this `handwm/` directory.

## What is here

| Path | Content |
|---|---|
| `training/cogvideox_image_to_video_correspondence_sft.py` | Training entry (velocity prediction; `--load_tensors` pre-encoded latents; ablation switches `--oneway_full` / `--oneway_masked` / `--no_mask_gate`) |
| `models/cogvideox_correspondence.py` | Architecture: 12-block control branch + zero-initialized bidirectional linear interactions (φ: generation→control, ψ: control→generation) with rendered-support (non-black PASC) mask gating |
| `models/cogvidex_combination.py` + `models/cogvideox_tracking.py` | The **PAM baseline** (multi-condition) combination model used for the baseline rows |
| `models/spatracker/` | Vendored SpaTracker (MF metric) |
| `appearance_gen/utils/dexycb_mesh_color_gen.py` / `oakink2_mesh_color_gen.py` | **PASC rendering** (implementation name `mesh_color`): MANO hand + object meshes rasterized into the target view (black background, baked/normal-based colors) |
| `appearance_gen/utils/encode_mesh_color_latents.py` | Control-latent + non-black mask encoding |
| `appearance_gen/utils/{gen_train_filelist_dexycb,gen_val_filelist_dexycb,gen_mesh_color_filelists,gen_train_controls_filelist,encode_feather_latents,gen_mixed_deblur_filelists,merge_latents}.py` | Training data / filelist preparation |
| `appearance_gen/utils/{dexycb_to_videos,description_extract,encode_oakink2_latents,oakink2_clips_gen,gen_oakink2_filelists,gen_hand_seg_oakink2,gen_oakink2_val_labels}.py` | Dataset-side preparation (DexYCB videos + captions; OakInk2 clips / hand seg / labels / latents) |
| `appearance_gen/utils/{plan_sim_windows,dexycb_sim_v2_cond_gen,gen_sim_v2_filelist,run_sim_ff10_chains}.py` | Sim-package → PASC condition rendering and chained generation (used by the grasp-pair experiment) |
| `scripts/dexycb/` | DexYCB data prep / inference (ours + PAM baseline) / metric drivers |
| `scripts/oakink2/` | OakInk2 P0→P7 pipeline (clips → caption → seg → PASC → depth → labels → latents → train → infer → eval) |
| `scripts/snapshots/` | **Paper-exact launch snapshots** (training + one-shot eval suites, zero CLI arguments) |
| `splits/` | DexYCB s0 validation keys (1,600 clips; the remaining 6,400 are the training split) |
| `testing/` | Metric implementations and eval drivers |
| `external/DepthCrafter/` | Vendored DepthCrafter (depth conditions for the PAM baseline) |
| `val_resources/` | Bundled demo resources (single-sample inference quickstart) |
| `gp9pairs/` | Grasp-pair (Figs. 5/7) generation inputs and our generated pair videos |

## Conventions

- **Run from this directory.** All launchers resolve paths relative to the repo
  root (`cd "$(dirname "$0")/../.."` inside them).
- **`ckpts/`** holds base/external weights (CogVideoX-5B-I2V, official PAM
  `dexycb_all_cond` / `oakink2_all_cond`, DepthCrafter, eval caches) — none are
  bundled; see `../README.md` for acquisition.
- **`data/`** holds datasets and derived artifacts — created by the prep
  scripts (`data/dexycb` → your DexYCB copy; `data/OakInk-v2*`,
  `data/dexycb_videos*`, `data/*_latents`,
  `data/grasp_pairs_x/grasp_pairs9`).
- **`exps/<run>/checkpoint-8000/`** training outputs (all quantitative results
  use the 8k-step checkpoint); **`eval_res/`** evaluation outputs.
- Two environments: `handwm` (training/inference/pixel metrics) and `hamer3`
  (HaMeR MPJPE / SAM 2.1 / MANO FK). Launchers accept `PYTHON`/`PY`/`HPY`
  overrides (defaults: `python`).

## Minimal demo

```bash
python testing/demo_run_correspondence_dexycb.py \
  --model_path ckpts/CogVideoX-5b-I2V \
  --transformer_path exps/20260915_160126_dexycb_correspondence_orig/checkpoint-8000/transformer \
  --data_root . \
  --caption_column val_resources/demo/prompts.txt \
  --video_column val_resources/demo/videos.txt \
  --control_column val_resources/demo/controls.txt \
  --evaluation_dir eval_res/demo \
  --num_samples 1
```

## Upstream acknowledgment

The upstream PAM repository (`GasaiYU/PAM`, Apache-2.0) provides the
CogVideoX-5B-I2V SFT framework, the tracking architecture
(`models/cogvideox_tracking.py`), the combination model
(`models/cogvidex_combination.py`), the SpaTracker integration, and the DexYCB
condition pipelines. HandWM's contributions (PASC single-control-stream
rendering, the correspondence architecture with bidirectional interaction and
mask gating, and the evaluation suites) are layered on top. Please cite both
papers when using this code.