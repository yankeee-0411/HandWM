<div align="center">

# HandWM: Interactive Video World Models with Explicit Hand-Object Dynamics

Chan Yan Ki<sup>1</sup>,
Wenzhao Zheng<sup>2,\*</sup>,
Zhenyan Zhu<sup>3</sup>,
Yu Zheng<sup>1</sup>,
Yunpeng Zhang<sup>4</sup>,
Yi Wu<sup>5</sup>,
Lei Chen<sup>1</sup>,
Jiwen Lu<sup>1</sup>

<sup>1</sup>Tsinghua University &nbsp;&nbsp; <sup>2</sup>University of California, Berkeley &nbsp;&nbsp; <sup>3</sup>University of the Chinese Academy of Sciences<br>
<sup>4</sup>PhiGent Robotics &nbsp;&nbsp; <sup>5</sup>Beihang University

<sup>\*</sup>Project leader

[![Project Page](https://img.shields.io/badge/Project-Page-2e5c4a?logo=googlechrome&logoColor=white)](https://yankeee-0411.github.io/HandWM/)
[![Paper](https://img.shields.io/badge/Paper-Preprint-b31b1b)](#citation)
[![Video](https://img.shields.io/badge/Video-5%3A20-ff4f00?logo=youtube&logoColor=white)](https://yankeee-0411.github.io/HandWM/#video)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-ffcc4d)](https://huggingface.co/Louis0411/HandWM)
[![ModelScope](https://img.shields.io/badge/ModelScope-Checkpoints-624aff)](https://modelscope.cn/models/Louis0411/HandWM)
[![Base model](https://img.shields.io/badge/%F0%9F%A4%97%20Base%20model-CogVideoX--5B--I2V-ffcc4d)](https://huggingface.co/zai-org/CogVideoX-5b-I2V)
[![Python](https://img.shields.io/badge/Python-3.10-3776ab?logo=python&logoColor=white)](#installation)
[![Reproduce](https://img.shields.io/badge/Guide-REPRODUCE.md-2e5c4a)](REPRODUCE.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](#license)

</div>

**TL;DR.** **HandWM** separates *what happens* from *how it looks*: a physics simulator evolves the 3D hand and object under contact, and a video model renders the result.
The two are linked by **PASC** (Pixel-Aligned Surface Conditioning), which rasterizes the future hand-object surfaces into the target view.
On DexYCB s0, FVD drops from 32.2 to **16.9** and hand-pose MPJPE from 31.1 to **21.5 mm** relative to released PAM.

<p align="center">
  <a href="https://yankeee-0411.github.io/HandWM/#video"><img src="assets/HandWM_presentation_v2_poster.jpg" width="100%" alt="Watch the HandWM presentation video"></a>
</p>

<p align="center">
  <sub>Click to watch the narrated presentation (5:20), or <a href="assets/HandWM_presentation_v2.mp4">open the video file</a>.</sub>
</p>

```text
I0 + hand controls ──► interaction dynamics ──► 3D states S_1:T ──► PASC ──► observation model ──► video
                       (handwm_interaction/)    MANO hand + object  (handwm/appearance_gen/)  (handwm/)
```

## Contents

- [Overview](#overview)
- [Installation](#installation)
- [Models and data](#models-and-data)
- [Quick start](#quick-start)
- [Interaction dynamics](#interaction-dynamics)
- [Training and evaluation](#training-and-evaluation)
- [Grasp-outcome pairs and air-grab probes](#grasp-outcome-pairs-and-air-grab-probes)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository structure](#repository-structure)
- [Results](#results)
- [Citation](#citation) · [Acknowledgements](#acknowledgements) · [License](#license)

## Overview

| Directory | Contents | Docs |
|---|---|---|
| [`handwm/`](handwm) | **Observation model**: CogVideoX-5B-I2V with PASC control and bidirectional geometry-appearance interaction; data preparation, training, inference and metrics for DexYCB and OakInk2 | [README](handwm/README.md) · [scripts](handwm/scripts/README.md) |
| [`handwm_interaction/`](handwm_interaction) | **Interaction dynamics** (Sec. 3.2): segmentation, mesh reconstruction, registration, hand estimation and MuJoCo grasp simulation | [README](handwm_interaction/README.md) |
| [`grasp_pairs/`](grasp_pairs) | 3D renders of success/failure grasp pairs (Figs. 5/7), software rasterizer | [pair inputs](handwm/gp9pairs/README.md) |
| [`airgrab_probes/`](airgrab_probes) | Air-grab perturbation probes on Hand2World and EgoHOI (Figs. 29–32) | [README](airgrab_probes/README.md) |
| [`hamer/`](hamer) | HaMeR hand estimator for MPJPE, with a headless-renderer patch | [README](hamer/README.md) |
| [`RealVDeblur/`](RealVDeblur) | Video deblurring for restored training targets (not needed for Tables 1–3) | [README](RealVDeblur/README.md) |

Two names differ between the paper and the code: PASC is called `mesh_color`, and the bidirectional interaction with rendered-support gating is called `correspondence`.

**Scope.** This release covers Tables 1–3, the interaction-dynamics module, the grasp-outcome pairs and the air-grab probes. The pipelines for Tables 4–7 and 9 are not included.

## Installation

### Requirements

The observation model uses two conda environments and the interaction dynamics three more:

| Environment | Used for | Install |
|---|---|---|
| `handwm` (Python 3.10) | training, inference, LPIPS / SSIM / PSNR, FVD, FID_hand, motion fidelity | [`requirements-core.txt`](handwm/requirements-core.txt), below |
| `hamer3` (Python 3.10) | HaMeR MPJPE, SAM 2.1 object masks, MANO and PASC rendering | [`requirements-hamer3.txt`](handwm/requirements-hamer3.txt), below |
| `handwm-sim`, `trellis2`, `handwm-wilor` | interaction-dynamics stages | [setup](handwm_interaction/README.md#installation) |

Run all commands from the repository root:

```bash
# observation model: training, inference, pixel metrics
conda create -n handwm python=3.10 -y && conda activate handwm
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 \
    --index-url https://download.pytorch.org/whl/cu128
pip install -r handwm/requirements-core.txt

# hand and object metrics, PASC rendering
conda create -n hamer3 python=3.10 -y && conda activate hamer3
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
    --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 setuptools==75.8.0 wheel
pip install --no-build-isolation -r handwm/requirements-hamer3.txt
```

- **GPU and PyTorch.** Blackwell GPUs (sm_120) need torch ≥ 2.7 with cu128, as above. On Ampere or Hopper, `handwm` also works with `torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121` from the `cu121` index.
- **Existing torch in `~/.local`.** Set `PYTHONNOUSERSITE=1` for pip and for every script. Otherwise pip reports "Requirement already satisfied" and leaves the environment empty.
- **Choosing the interpreter.** Most launchers accept `PYTHON`, `PY` or `HPY` (the `hamer3` interpreter); the default is `python`.
- `hamer/` is used from source and needs no install. Deblurring has its own [`requirements.txt`](RealVDeblur/requirements.txt).

## Models and data

No weights or datasets are stored in the repository, only small demo clips. Download what you need:

| Asset | Needed for | Location |
|---|---|---|
| [CogVideoX-5B-I2V](https://huggingface.co/zai-org/CogVideoX-5b-I2V) (formerly under `THUDM`) | all training and inference | `handwm/ckpts/CogVideoX-5b-I2V/` |
| HandWM checkpoints ([Hugging Face](https://huggingface.co/Louis0411/HandWM) · [ModelScope](https://modelscope.cn/models/Louis0411/HandWM)): DexYCB main model, three Table 3 ablations, OakInk2 model, about 15 GB each | inference and evaluation | `handwm/exps/<run>/checkpoint-8000/`; run names in [`REPRODUCE.md`](REPRODUCE.md#1-weights) |
| [PAM](https://github.com/GasaiYU/PAM) checkpoints (`dexycb_all_cond`, `oakink2_all_cond`) | baseline rows | `handwm/ckpts/` |
| [HaMeR](https://github.com/geopavlakos/hamer) checkpoint | MPJPE | `hamer/_DATA/` |
| [MANO](https://mano.is.tue.mpg.de) (registration required) | MPJPE, PASC rendering, simulation | `hamer/_DATA/data/mano/`; for simulation, `mano_models/` in the DexYCB root |
| [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B), Grounding DINO, SAM 2.1, [WiLoR](https://github.com/rolpotamias/WiLoR) | interaction dynamics | [details](handwm_interaction/README.md#external-data-and-models) |
| [DexYCB](https://dex-ycb.github.io/) s0: 6,400 training / 1,600 validation clips | Tables 1 and 3, simulation | `handwm/data/dexycb/` |
| [OakInk-v2](https://huggingface.co/datasets/kelvin34501/OakInk-v2): 3,000 training / 1,600 evaluation clips | Table 2 | `handwm/data/OakInk-v2/` |

Download the HandWM checkpoints straight into `handwm/exps/`. This gets the main model; drop `--include` for all five (about 70 GB):

```bash
cd handwm
hf download Louis0411/HandWM --include "20260915_160126_dexycb_correspondence_orig/*" --local-dir exps
# or from ModelScope
modelscope download Louis0411/HandWM --include "20260915_160126_dexycb_correspondence_orig/*" --local-dir exps
```

Metric weights (SpaTracker, I3D, ZoeDepth, FID Inception), DepthCrafter and RealVDeblur are listed in [`REPRODUCE.md`](REPRODUCE.md#1-weights). One script checks the base model, I3D and LPIPS weights against SHA-256 sums and downloads whatever is missing:

```bash
cd handwm
python scripts/prepare_eval_cache.py --fetch     # omit --fetch to verify only
```

Behind a slow network, set `HF_ENDPOINT=https://hf-mirror.com`.

## Quick start

**1. Generate one clip.** With the base model and the main checkpoint in place, run the bundled DexYCB demo (49 frames at 480×720):

```bash
cd handwm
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

The result is `handwm/eval_res/demo/generated/generated_0000.mp4`, with the reference clip under `gt/`.

**2. Smoke test.** This needs only the base model and one GPU with at least 40 GB, not our checkpoint or a dataset. From the repository root:

```bash
PYTHON=/path/to/handwm-env/bin/python bash scripts/smoke_test.sh 0    # argument = GPU id
SMOKE_STAGES="0,1" PYTHON=... bash scripts/smoke_test.sh              # static checks and imports only
```

It runs static checks, imports, latent encoding of the demo clip, three training steps, one inference and the pixel metrics (plus FVD if the I3D weights are present). The result only shows that the code path works; the three-step checkpoint is not a usable model.

<details>
<summary>Smoke-test stages and outputs</summary>

| Stage | Check |
|---|---|
| 0 | `bash -n` and `py_compile` on every script |
| 1 | library and model imports |
| 2 | VAE latents, T5 embeddings and filelists for one sample |
| 3 | three training steps on one GPU |
| 4 | inference from the smoke checkpoint |
| 5 | LPIPS / SSIM / PSNR, optional FVD |
| 6 (opt-in) | `handwm_interaction` unit tests; first run `bash scripts/setup_sim_env.sh` |

Outputs go to `handwm/data/smoke_train_latents`, `handwm/exps/smoke_dexycb_correspondence` and `handwm/eval_res/smoke`, all gitignored.

</details>

## Interaction dynamics

From one RGB-D observation and a set of hand controls, this module produces a 3D hand-object trajectory. The object is a free rigid body moved only by contact and gravity; it is never attached to the hand or posed directly.

| Stage | Method | Script |
|---|---|---|
| Object mask | Grounding DINO + SAM 2 | `segment_object.py` |
| Textured mesh | TRELLIS.2 | `reconstruct_mesh.py` |
| Metric scale and pose | back-projection + trimmed similarity ICP | `register_object.py` |
| Hand shape and trajectory | WiLoR | `estimate_hand.py` |
| Contact simulation | CoACD + MuJoCo, force-limited PD control | `simulate.py` |

Set the interpreters and data paths once, then run every stage with the simulation environment's Python:

```bash
cp handwm_interaction/configs/paths.example.yaml handwm_interaction/configs/paths.yaml   # then edit it
python handwm_interaction/scripts/run_pipeline.py \
  --paths handwm_interaction/configs/paths.yaml \
  --config handwm_interaction/configs/example_replay.yaml
```

Stages that already succeeded are skipped on a rerun. In this example the hand moves the box by about 2 cm without lifting it. The Fig. 6 sequences are `sequence01_can_lift.yaml` and `sequence03_box_lateral.yaml`. Output formats, parameters and known limitations are in the [module README](handwm_interaction/README.md).

## Training and evaluation

Run these from `handwm/`, after preparing the data as described in [`REPRODUCE.md`](REPRODUCE.md#3-experiment-by-experiment-mapping).

**Train.** The DexYCB launchers take no arguments and use eight GPUs with a total batch size of 32. All reported numbers use the 8,000-step checkpoint.

```bash
bash scripts/snapshots/train_dexycb_correspondence_orig.sh                 # main model (Tables 1 and 3)
bash scripts/snapshots/train_dexycb_correspondence_oneway_orig.sh          # ablation: one-way, full
bash scripts/snapshots/train_dexycb_correspondence_nomaskgate_orig.sh      # ablation: bidirectional, full
bash scripts/snapshots/train_dexycb_correspondence_oneway_masked_orig.sh   # ablation: one-way, masked
bash scripts/oakink2/train_oakink2_correspondence.sh                       # OakInk2 model (Table 2)
```

**Check a filelist** before a long run. Use absolute paths in every column; relative ones resolve against `--data_root`.

```bash
python appearance_gen/utils/validate_filelist.py \
    --filelist_dir data/dexycb_train_latents_deblur_orig/train_filelist
```

**Evaluate** on the 1,600 DexYCB validation clips (`8` = number of shards, one GPU each):

```bash
export EVAL_DIR=exps/20260915_160126_dexycb_correspondence_orig/checkpoint-8000
TRANSFORMER_PATH=$EVAL_DIR/transformer bash scripts/dexycb/run_infer_dexycb_val_correspondence.sh 8
bash scripts/dexycb/run_eval_dexycb_val.sh "" 8         # full frame: LPIPS, SSIM, PSNR, MF, FVD
bash scripts/dexycb/run_eval_dexycb_val_hand.sh "" 8    # hand crop: LPIPS, SSIM, PSNR, FID
PYTHON=/path/to/hamer3-env/bin/python bash scripts/dexycb/run_eval_dexycb_val_mpjpe.sh 8    # MPJPE
```

Per-sample metrics that already exist are skipped, so an interrupted evaluation resumes. The MPJPE script reports two values; the paper uses `mpjpe_gt`, measured against the annotated joints.

## Grasp-outcome pairs and air-grab probes

**Grasp-outcome pairs** (Figs. 5/7) compare nearly identical hand trajectories where one grasp succeeds and the other fails. With the `grasp_pairs9` simulation package in `handwm/data/grasp_pairs_x/grasp_pairs9/`, run from `handwm/`:

```bash
python ../grasp_pairs/render_pair3d.py    # 3D pair renders → grasp_pairs/outputs/
bash gp9pairs/render_conditions.sh        # PASC controls (hamer3 environment, EGL)
bash gp9pairs/gen_corr_chain.sh           # generation with the main checkpoint (GPUS=2,3 by default)
python gp9pairs/make_pair_videos.py       # control | generated → gp9pairs/outputs/
```

**Air-grab probes** (Figs. 29–32) push the hand controls away from the object and test whether Hand2World and EgoHOI still move it. Neither model is vendored; setup and commands are in the [probe README](airgrab_probes/README.md).

## Reproducing the paper

[`REPRODUCE.md`](REPRODUCE.md) gives the entry points, weights, data preparation, expected numbers and metric protocol for each experiment.

| Result | How |
|---|---|
| Table 1, HandWM | [Training and evaluation](#training-and-evaluation), above |
| Table 1, PAM | `handwm/scripts/dexycb/run_infer_dexycb_val.sh`, then the same metric scripts |
| Table 2 (OakInk2) | `handwm/scripts/oakink2/`, stages P0–P7 |
| Table 3 (ablations) | `handwm/scripts/snapshots/`: one training script and one evaluation suite per row |
| Fig. 3, Figs. 13–16 | `handwm/testing/visualize_mpjpe_dexycb.py`, `visualize_diff_dexycb.py` |
| Figs. 5/7, Figs. 29–32 | [Grasp-outcome pairs and air-grab probes](#grasp-outcome-pairs-and-air-grab-probes) |
| Fig. 6 trajectories | `handwm_interaction/configs/sequence01_can_lift.yaml`, `sequence03_box_lateral.yaml` |

The archived simulation runs differ from the shipped pipeline in a few [documented details](handwm_interaction/README.md#relation-to-the-papers-example-sequences).

## Repository structure

```text
├── handwm/                      # observation model (fork of PAM)
│   ├── training/                #   training entry points and dataset
│   ├── models/                  #   correspondence transformer, PAM baseline, SpaTracker
│   ├── appearance_gen/utils/    #   PASC rendering, latents, filelists
│   ├── scripts/                 #   dexycb/, oakink2/, snapshots/ (paper configurations), smoke/
│   ├── testing/                 #   inference and metrics
│   ├── gp9pairs/                #   grasp-pair generation
│   └── val_resources/           #   bundled demo clips
├── handwm_interaction/          # interaction dynamics: configs/, scripts/, tests/
├── grasp_pairs/                 # 3D grasp-pair renders
├── airgrab_probes/              # hand2world/, egohoi/
├── hamer/, RealVDeblur/         # third-party forks
├── scripts/                     # smoke_test.sh, setup_sim_env.sh
├── assets/                      # presentation video and preview image
└── REPRODUCE.md, NOTICE.md, LICENSE
```

## Results

PAM and HandWM share one protocol: 49 frames at 480×720, 50 sampling steps, dynamic CFG 6.0 and 1,600 clips per dataset. H- marks hand-crop metrics and MPJPE is in mm. Better values are in bold.

**DexYCB s0 (Table 1) and OakInk2 (Table 2)**

| Dataset | Method | LPIPS ↓ | SSIM ↑ | PSNR ↑ | MF ↑ | FVD ↓ | H-FID ↓ | H-LPIPS ↓ | H-SSIM ↑ | H-PSNR ↑ | MPJPE ↓ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| DexYCB | PAM | 0.129 | 0.860 | 26.3 | **0.835** | 32.2 | 4.81 | 0.171 | 0.771 | 22.6 | 31.1 |
| DexYCB | HandWM (ours) | **0.101** | **0.882** | **27.1** | 0.834 | **16.9** | **3.40** | **0.135** | **0.803** | **23.6** | **21.5** |
| OakInk2 | PAM | 0.0793 | 0.868 | 26.1 | 0.992 | 36.2 | **6.43** | 0.101 | 0.800 | 24.4 | 21.7 |
| OakInk2 | HandWM (ours) | **0.0618** | **0.883** | **27.2** | **1.03** | **31.9** | 7.36 | **0.0813** | **0.826** | **24.9** | **19.3** |

**Object alignment.** Generated objects are compared with the annotations (Ann.) and with the same estimator run on the real video (pGT). 2D errors are in pixels, 3D errors in mm.

| Dataset | Method | Ann. IoU ↑ | Ann. 2D ↓ | Ann. 3D ↓ | pGT IoU ↑ | pGT 2D ↓ | pGT 3D ↓ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| DexYCB | PAM | 0.727 | 7.50 | 78.8 | 0.816 | 5.40 | 50.5 |
| DexYCB | HandWM (ours) | **0.759** | **6.20** | **76.8** | **0.859** | **3.90** | **41.7** |
| OakInk2 | PAM | 0.535 | 31.8 | 83.0 | 0.847 | 6.60 | **29.6** |
| OakInk2 | HandWM (ours) | **0.546** | **31.3** | 83.0 | **0.868** | **6.50** | 30.0 |

**Interaction ablation on DexYCB (Table 3, selected metrics).** *Masked* injects control only where hand or object surfaces are rendered; *full* injects it everywhere.

| PASC variant | LPIPS ↓ | FVD ↓ | H-FID ↓ | MPJPE ↓ | Ann. IoU ↑ | pGT 3D ↓ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| One-way, full | 0.189 | 98.2 | 4.19 | 29.0 | 0.744 | 59.4 |
| Bidirectional, full | 0.199 | 103 | 4.43 | 23.5 | 0.755 | 60.2 |
| One-way, masked | 0.111 | 17.1 | 3.65 | 27.2 | 0.736 | 45.0 |
| **Bidirectional, masked (ours)** | **0.101** | **16.9** | **3.40** | **21.5** | **0.759** | **41.7** |

Masking mainly improves visual quality; bidirectional interaction mainly improves hand pose.

## Citation

```bibtex
@misc{ki2026handwm,
  title  = {HandWM: Interactive Video World Models with Explicit Hand-Object Dynamics},
  author = {Ki, Chan Yan and Zheng, Wenzhao and Zhu, Zhenyan and Zheng, Yu and Zhang, Yunpeng and Wu, Yi and Chen, Lei and Lu, Jiwen},
  note   = {Preprint},
  year   = {2026}
}
```

## Acknowledgements

We build on [PAM](https://github.com/GasaiYU/PAM), [CogVideoX](https://github.com/THUDM/CogVideoX), [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [WiLoR](https://github.com/rolpotamias/WiLoR), [HaMeR](https://github.com/geopavlakos/hamer), [RealVDeblur](https://github.com/OpenImagingLab/RealVDeblur), [DepthCrafter](https://github.com/Tencent/DepthCrafter) and SpatialTracker, and on the [DexYCB](https://dex-ycb.github.io/) and [OakInk2](https://huggingface.co/datasets/kelvin34501/OakInk-v2) datasets. Please cite the corresponding papers when using these components. Full attribution: [NOTICE.md](NOTICE.md).

## License

Code: [Apache-2.0](LICENSE). Third-party components keep their upstream licenses, listed in [NOTICE.md](NOTICE.md). The HandWM checkpoints contain CogVideoX-5B-I2V weights and fall under the [CogVideoX License](https://huggingface.co/zai-org/CogVideoX-5b-I2V/blob/main/LICENSE), which requires registration for commercial use. Other model weights and datasets are not redistributed and keep their own terms; in particular, MANO requires registration and WiLoR weights are CC BY-NC-ND.
