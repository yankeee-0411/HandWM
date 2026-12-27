"""单卡 Correspondence 推理入口（DexYCB）：直接调用 evaluation_correspondence_dexycb.generate_video。

唯一控制流 = mesh_color.mp4（黑底彩色手物渲染），经 controls.txt（借 normal 槽位）读入。
支持多卡数据分片：--num_shards N --shard_idx i（CUDA_VISIBLE_DEVICES=k + --shard_idx k）。
"""
import argparse
import os
import sys

import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(current_dir, '..'))

from evaluation_correspondence_dexycb import generate_video


def main():
    parser = argparse.ArgumentParser(description="PAM correspondence inference (DexYCB, single GPU, shardable)")
    parser.add_argument("--model_path", type=str, default="ckpts/CogVideoX-5b-I2V")
    parser.add_argument("--transformer_path", type=str, required=True, help="Correspondence 训练产物目录")
    parser.add_argument("--data_root", type=str, default=".")
    parser.add_argument("--caption_column", type=str, required=True)
    parser.add_argument("--video_column", type=str, required=True)
    parser.add_argument("--control_column", type=str, required=True, help="controls.txt（mesh_color.mp4 列表）")
    parser.add_argument("--evaluation_dir", type=str, default="eval_res/demo_correspondence")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_samples", type=int, default=-1, help="处理样本数；-1=全部（受分片影响）")
    parser.add_argument("--start_idx", type=int, default=0, help="起始样本索引（分片时自动计算覆盖此项）")
    parser.add_argument("--shard_idx", type=int, default=0, help="数据分片索引（0-based）")
    parser.add_argument("--num_shards", type=int, default=1, help="总分片数")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_group_gt", action="store_true",
                        help="skip only the group/ debug grid video; generated/ and gt/ are still "
                             "exported so downstream metrics keep working")
    parser.add_argument("--skip_gt", action="store_true",
                        help="export generated/ only (skip gt/ AND group/); WARNING: without gt/ "
                             "evaluate_metrics_dexycb.py finds an empty index set and metrics are "
                             "impossible — use only for pure regeneration runs")
    parser.add_argument("--mask_gate", choices=["ckpt", "on", "off"], default="ckpt",
                        help="Interaction mask gate: 'ckpt' uses use_mask_gate from the checkpoint's "
                             "config.json; 'on'/'off' override it")
    parser.add_argument("--no_mask_gate", dest="mask_gate", action="store_const", const="off",
                        help="Alias for --mask_gate off")
    parser.add_argument("--indices_file", type=str, default=None,
                        help="精确待办 idx 清单(全局编号,每行一个);设置后覆盖窗口分片逻辑,均衡续跑用")
    args = parser.parse_args()

    if args.skip_gt:
        print("[WARNING] --skip_gt: exporting generated/ only (no gt/, no group/). "
              "evaluate_metrics_dexycb.py intersects generated/ with gt/, so metrics "
              "on this run will report ZERO samples.", flush=True)


    # 分片：从 video_column 行数读 total，算本片的 start_idx / num_samples
    if args.num_shards > 1:
        with open(os.path.join(args.data_root, args.video_column)) as f:
            total = sum(1 for ln in f if ln.strip())
        per = (total + args.num_shards - 1) // args.num_shards   # ceil
        start_idx = args.shard_idx * per
        num_samples = per
        print(f"[shard {args.shard_idx}/{args.num_shards}] total={total} start={start_idx} num={num_samples}")
    else:
        start_idx = args.start_idx
        num_samples = args.num_samples

    generate_video(
        prompt=None,
        model_path=args.model_path,
        generate_type="i2v",
        dtype=torch.bfloat16,
        seed=args.seed,
        data_root=args.data_root,
        caption_column=args.caption_column,
        control_column=args.control_column,
        video_column=args.video_column,
        num_samples=num_samples,
        evaluation_dir=args.evaluation_dir,
        fps=15,
        transformer_path=args.transformer_path,
        ordinal=True,
        device=args.device,
        num_inference_steps=args.num_inference_steps,
        start_idx=start_idx,
        save_group=not (args.skip_group_gt or args.skip_gt),
        save_gt=not args.skip_gt,
        indices_file=args.indices_file,
        mask_gate=args.mask_gate,
    )


if __name__ == "__main__":
    main()
