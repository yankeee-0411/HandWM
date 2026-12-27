"""单卡 motion 推理入口（DexYCB）：直接调用 evaluation_comb_dexycb.generate_video，绕过多进程 Pool。

支持多卡数据分片：--num_shards N --shard_idx i，把样本均分 N 份，本进程处理第 i 份
（每张卡一个进程，CUDA_VISIBLE_DEVICES=k + --shard_idx k --num_shards N）。
与 demo_run.py(oakink2) 的区别：用 label_column 而非 hand_column/seg_mask_column。
"""
import argparse
import os
import sys

import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(current_dir, '..'))

from evaluation_comb_dexycb import generate_video


def main():
    parser = argparse.ArgumentParser(description="PAM motion inference (DexYCB, single GPU, shardable)")
    parser.add_argument("--model_path", type=str, default="ckpts/CogVideoX-5b-I2V")
    parser.add_argument("--transformer_path", type=str, default="ckpts/dexycb_all_cond")
    parser.add_argument("--data_root", type=str, default=".")
    parser.add_argument("--caption_column", type=str, required=True)
    parser.add_argument("--video_column", type=str, required=True)
    parser.add_argument("--tracking_column", type=str, required=True)
    parser.add_argument("--normal_column", type=str, required=True)
    parser.add_argument("--depth_column", type=str, required=True)
    parser.add_argument("--label_column", type=str, required=True)
    parser.add_argument("--evaluation_dir", type=str, default="eval_res/demo_dexycb")
    parser.add_argument("--used_conditions", type=str, default="seg_mask,depth,hand_keypoints")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_samples", type=int, default=-1, help="处理样本数；-1=全部（受分片影响）")
    parser.add_argument("--start_idx", type=int, default=0, help="起始样本索引（分片时自动计算覆盖此项）")
    parser.add_argument("--shard_idx", type=int, default=0, help="数据分片索引（0-based）")
    parser.add_argument("--num_shards", type=int, default=1, help="总分片数")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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
        tracking_column=args.tracking_column,
        normal_column=args.normal_column,
        depth_column=args.depth_column,
        label_column=args.label_column,
        video_column=args.video_column,
        num_samples=num_samples,
        evaluation_dir=args.evaluation_dir,
        fps=15,
        transformer_path=args.transformer_path,
        ordinal=True,
        device=args.device,
        used_conditions=[c for c in args.used_conditions.split(",") if c],
        num_inference_steps=args.num_inference_steps,
        start_idx=start_idx,
    )


if __name__ == "__main__":
    main()
