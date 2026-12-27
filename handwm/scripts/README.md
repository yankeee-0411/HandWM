# scripts/ 一键脚本索引

按数据集分为子目录。DexYCB 脚本自带 `cd "$(dirname "$0")/../.."` 定位仓库根，可从任意目录启动；
OakInk2 脚本内路径相对仓库根，**必须从仓库根执行**。实验对应表见 `../REPRODUCE.md`。

## snapshots/（论文精确配置，零 CLI 参数）

表 1/2/3 的训练入口（主模型 + 三个消融配置）：

| 脚本 | 配置 | 论文位置 |
|---|---|---|
| `train_dexycb_correspondence_orig.sh` | 双向 + mask 门控，原始 GT 目标 | 表 1 "Ours" / 表 3 "Ours (bi-dir., masked)" |
| `train_dexycb_correspondence_oneway_orig.sh` | `--oneway_full` 单向全域注入 | 表 3 "PASC one-way, full" |
| `train_dexycb_correspondence_nomaskgate_orig.sh` | `--no_mask_gate` 双向去门控 | 表 3 "PASC bi-dir., full" |
| `train_dexycb_correspondence_oneway_masked_orig.sh` | `--oneway_masked` 单向+门控 | 表 3 "PASC one-way, masked" |

评测套件（推理 → 去模糊参照 → 全图/手部双口径 → 汇总，断点续跑）：
`run_eval_full_suite_corr_{orig,oneway_orig,nomaskgate_orig,oneway_masked_orig}.sh`；
metrics-only（免推理重算）：`run_metrics_only.sh <variant>`（4 变体）；MPJPE 批跑：`run_mpjpe_corr_configs.sh`（4 配置，hamer3）。
数据准备：`prepare_deblur_mix_datasets.sh`（去模糊收益排名 + 原始/mix 目标 filelist + val top-640 参照排名）。

## dexycb/（数据准备 / 推理 / 指标驱动）

| 脚本 | 用途 |
|---|---|
| `prepare_train_dexycb.sh` | 全部视频 video.mp4（train + val）+ train filelist |
| `run_depth_dexycb.sh` | DepthCrafter 深度条件（PAM 基线多条件流） |
| `run_mesh_color_dexycb.sh` | PASC（mesh_color）渲染，多进程 EGL |
| `prepare_latents_dexycb.sh` | 原始目标 latents 预计算（含 struct_targets 用的 seg_mask_latents） |
| `prepare_latents_dexycb_feather.sh` | 去模糊 GT 视频 latents 编码（filelist scaffold 来源） |
| `prepare_eval_gt_deblur{,_mix}.py` | 评测的去模糊 GT 参照目录生成（full/mix 口径；非 orig 模式分支用） |
| `run_infer_dexycb_val.sh` | PAM 基线 val 1600 推理（默认官方权重 `ckpts/dexycb_all_cond`，`TRANSFORMER_PATH` 可覆盖） |
| `run_infer_dexycb_val_correspondence.sh` | Ours（correspondence/PASC）val 推理（`TRANSFORMER_PATH`/`EVAL_DIR` 环境变量） |
| `run_eval_dexycb_val.sh` / `run_eval_dexycb_val_hand.sh` | 全图（LPIPS/SSIM/PSNR/MF + FVD）与手部（LPIPS/SSIM/PSNR + FID_hand）指标驱动 |
| `run_eval_dexycb_val_mpjpe.sh` | MPJPE 指标驱动（hamer3 env） |

DexYCB 数据链：`prepare_train_dexycb.sh → run_depth_dexycb.sh → prepare_latents_dexycb.sh`
（基线侧）；PASC 侧 `run_mesh_color_dexycb.sh → appearance_gen/utils/encode_mesh_color_latents.py
→ gen_mesh_color_filelists.py`。

## oakink2/（表 2 流水线 P0→P7）

按序：`run_extract_object_repair.sh`（P0）→ `run_clips_oakink2.sh`（P1）→
`run_caption_oakink2.sh`（P2, LLaVA-NeXT）→ `run_hand_seg_oakink2.sh`（P3a）→
`run_mesh_color_oakink2.sh`（P3b, PASC）→ `run_depth_oakink2.sh`（P3c, PAM 基线）→
`run_kpts_oakink2.sh`（P4, GT labels；`oakink2_mano_kpts.py` MANO FK）→
`run_latents_oakink2.sh`（P5, latents）→ `train_oakink2_correspondence{,_smoke}.sh`（P6）→
`run_infer_oakink2_val.sh`（P7a, ours）/ `run_infer_oakink2_official.sh`（P7b, 官方基线）→
`run_eval_full_suite_oakink2.sh`（指标全家）。辅助：`run_preprocess_all.sh`（顺序编排 P1–P5）。
