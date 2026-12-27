"""可视化 baseline vs. mine 逐样本差异最大的生成结果。

从两侧 {eval_dir}/metrics/per_sample.csv 读逐样本指标，按 dlpips = lpips_mine - lpips_base
排序，取降幅最大（mine 更好）与升幅最大（mine 更差）各 --num_top 个样本，
生成三行竖排对比视频（baseline / mine / GT 同帧对齐）与一张 contact_sheet.png。

输出 {out_dir}/：
  better{i}_{idx:04d}.mp4 / worse{i}_{idx:04d}.mp4：三行竖排，帧上角标 idx 与两侧 LPIPS；
  contact_sheet.png：每样本 1/4、1/2、3/4 帧处三联横排（baseline | mine | GT），
  better 段在上、worse 段在下，行首标题标 idx 与 LPIPS/PSNR。
纯 CPU，无需模型推理。
用法:
  python3 testing/visualize_diff_dexycb.py \
      --base_dir eval_res/demo_dexycb_val \
      --mine_dir eval_res/20260828_154702_dexycb_edge_feather/checkpoint-8000
"""
import argparse
import csv
import os

import cv2
import numpy as np
from decord import VideoReader


def load_csv(path):
    d = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            d[int(row["idx"])] = {k: float(v) for k, v in row.items() if k != "idx"}
    return d


def read_video(path):
    vr = VideoReader(path)
    return vr.get_batch(list(range(len(vr)))).asnumpy()


def make_video(sample, videos, out_path, fps=6):
    b, m, gt = videos["base"], videos["mine"], videos["gt"]
    t_min = min(b.shape[0], m.shape[0], gt.shape[0])
    h, w = gt.shape[1:3]
    tag = (f"idx={sample['idx']:04d}  B:{sample['lpips_base']:.3f}/M:{sample['lpips_mine']:.3f}"
           f"  dlpips={sample['dlpips']:+.3f}")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h * 3))
    for t in range(t_min):
        rows = [b[t], m[t], gt[t]]
        frame = np.concatenate([cv2.resize(r, (w, h)) for r in rows], axis=0)
        cv2.putText(frame, tag, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "base", (8, h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, "mine", (8, 2 * h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        writer.write(frame)
    writer.release()


def sheet_row(sample, videos, thumb_w):
    """每样本一行：标题 + 3 个分布帧的 (base|mine|GT) 三联横排，缩到 thumb_w 宽。"""
    b, m, gt = videos["base"], videos["mine"], videos["gt"]
    t_min = min(b.shape[0], m.shape[0], gt.shape[0])
    picks = sorted({t_min // 4, t_min // 2, 3 * t_min // 4})
    triplets = []
    for t in picks:
        cols = []
        for key, color in (("base", (0, 0, 255)), ("mine", (0, 255, 0)), ("gt", (255, 255, 255))):
            img = videos[key][t].copy()
            cv2.putText(img, key, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cols.append(img)
        triplets.append(np.concatenate(cols, axis=1))
    row = np.concatenate(triplets, axis=0)                      # (3H*?, ...) 竖排 3 组
    scale = thumb_w / row.shape[1]
    row = cv2.resize(row, (thumb_w, int(row.shape[0] * scale)))
    header = np.full((28, thumb_w, 3), 30, np.uint8)
    text = (f"{sample['tag']}{sample['rank']} idx={sample['idx']:04d}  "
            f"LPIPS {sample['lpips_base']:.3f}->{sample['lpips_mine']:.3f}  "
            f"PSNR {sample['psnr_base']:.1f}->{sample['psnr_mine']:.1f}dB")
    cv2.putText(header, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return np.concatenate([header, row], axis=0)


def main():
    parser = argparse.ArgumentParser(description="可视化 baseline vs. mine 差异最大样本")
    parser.add_argument("--base_dir", type=str, required=True)
    parser.add_argument("--mine_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=None, help="默认 {mine_dir}/diff_vis")
    parser.add_argument("--num_top", type=int, default=5)
    parser.add_argument("--csv_name", type=str, default=os.path.join("metrics", "per_sample.csv"))
    args = parser.parse_args()

    base = load_csv(os.path.join(args.base_dir, args.csv_name))
    mine = load_csv(os.path.join(args.mine_dir, args.csv_name))
    samples = []
    for idx in sorted(set(base) & set(mine)):
        samples.append({"idx": idx,
                        "lpips_base": base[idx]["lpips"], "lpips_mine": mine[idx]["lpips"],
                        "psnr_base": base[idx]["psnr"], "psnr_mine": mine[idx]["psnr"],
                        "dlpips": mine[idx]["lpips"] - base[idx]["lpips"]})
    print(f"共同样本: {len(samples)}")

    better = sorted(samples, key=lambda s: s["dlpips"])[:args.num_top]
    worse = sorted(samples, key=lambda s: -s["dlpips"])[:args.num_top]
    for rank, s in enumerate(better):
        s.update(tag="better", rank=rank + 1)
    for rank, s in enumerate(worse):
        s.update(tag="worse", rank=rank + 1)
    print("better:", [(s["idx"], round(s["dlpips"], 3)) for s in better])
    print("worse: ", [(s["idx"], round(s["dlpips"], 3)) for s in worse])

    out_dir = args.out_dir or os.path.join(args.mine_dir, "diff_vis")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for s in better + worse:
        videos = {"base": read_video(os.path.join(args.base_dir, "generated", f"generated_{s['idx']:04d}.mp4")),
                  "mine": read_video(os.path.join(args.mine_dir, "generated", f"generated_{s['idx']:04d}.mp4")),
                  "gt": read_video(os.path.join(args.mine_dir, "gt", f"gt_{s['idx']:04d}.mp4"))}
        make_video(s, videos, os.path.join(out_dir, f"{s['tag']}{s['rank']}_{s['idx']:04d}.mp4"))
        rows.append(sheet_row(s, videos, thumb_w=1440))
    cv2.imwrite(os.path.join(out_dir, "contact_sheet.png"), np.concatenate(rows, axis=0))
    print(f"完成: {out_dir}/ ({len(better + worse)} 个 mp4 + contact_sheet.png)")


if __name__ == "__main__":
    main()
