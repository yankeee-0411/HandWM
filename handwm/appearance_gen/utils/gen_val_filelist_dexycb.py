"""为 DexYCB s0 验证集（1600 个）生成 6 个 filelist + caption 映射。

只输出 splits/dexycb_s0_val_keys.json 清单内的样本（不扫描 dexycb_videos 全目录，
避免混入 train 视频）；缺 masked_color.mp4 的样本默认跳过，见 --allow_missing_depth。

产出（--out_dir，默认 data/dexycb_val_filelist/）：
  videos.txt   : data/dexycb_videos/{s}/{sess}/{cam}/video.mp4
  depths.txt   : data/dexycb_depth/{s}/{sess}/{cam}/masked_color.mp4
  labels.txt   : data/dexycb/{s}/{sess}/{cam}          （目录，含 labels_*.npz）
  tracking.txt : 同 videos.txt（占位复用，必须真实可读）
  normals.txt  : 同 depths.txt（占位复用，永不读取）
  prompts.txt  : 每行一个 caption 文本（来自 dexycb_prompt.jsonl.response）
"""
import argparse
import json
import os


def cam_key_from_video(video_path: str) -> str:
    parts = video_path.split("/")
    return "/".join(parts[-4:-1])  # {s}/{sess}/{cam}


def load_prompt_map(jsonl_path):
    """返回 {cam_key: response}。"""
    m = {}
    with open(jsonl_path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            d = json.loads(ln)
            key = cam_key_from_video(d["video_path"])
            m[key] = d["response"].strip()
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keys_json", default="splits/dexycb_s0_val_keys.json")
    p.add_argument("--video_root", default="data/dexycb_videos")
    p.add_argument("--depth_root", default="data/dexycb_depth")
    p.add_argument("--label_root", default="data/dexycb")
    p.add_argument("--prompt_jsonl", default="dexycb_prompt.jsonl")
    p.add_argument("--out_dir", default="data/dexycb_val_filelist")
    p.add_argument("--allow_missing_depth", action="store_true",
                   help="keep clips without DepthCrafter depth and point their depth column at the RGB "
                        "video. HandWM never reads that column; the PAM baseline does, so do not use "
                        "this flag when preparing PAM inputs")
    args = p.parse_args()

    keys = json.load(open(args.keys_json))
    prompt_map = load_prompt_map(args.prompt_jsonl)
    print(f"清单 {len(keys)} 个样本，caption 覆盖 {len(set(keys) & set(prompt_map))}")

    rows = {"videos": [], "depths": [], "labels": [], "tracking": [], "normals": [], "prompts": []}
    missing_caption, missing_video, missing_depth = [], [], []
    for key in keys:
        rel_video = os.path.join(args.video_root, key, "video.mp4")
        rel_depth = os.path.join(args.depth_root, key, "masked_color.mp4")
        rel_label = os.path.join(args.label_root, key)

        if key not in prompt_map:
            missing_caption.append(key)
            continue
        if not os.path.exists(rel_video):
            missing_video.append(key)
            continue
        if not os.path.exists(rel_depth):
            missing_depth.append(key)
            if not args.allow_missing_depth:
                continue
            rel_depth = rel_video

        rows["videos"].append(rel_video)
        rows["depths"].append(rel_depth)
        rows["labels"].append(rel_label)
        rows["tracking"].append(rel_video)   # 占位复用 video（必须真实可读）
        rows["normals"].append(rel_depth)    # 占位复用 depth（永不读取）
        rows["prompts"].append(prompt_map[key])

    for tag, miss in [("caption", missing_caption), ("video", missing_video), ("depth", missing_depth)]:
        if miss:
            print(f"[warn] {len(miss)} 个样本缺 {tag}: {miss[:3]} ...")

    os.makedirs(args.out_dir, exist_ok=True)
    for name, lines in rows.items():
        out = os.path.join(args.out_dir, f"{name}.txt")
        with open(out, "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        print(f"  {name}.txt : {len(lines)} 行 -> {out}")

    # 一致性校验
    n = len(rows["videos"])
    if n == 0:
        raise SystemExit("[error] filelist is empty: generate the videos (and depth, unless "
                         "--allow_missing_depth is set) first")
    assert all(len(v) == n for v in rows.values()), "filelist 行数不一致!"
    print(f"\nOK: 共 {n}/{len(keys)} 个样本，6 个 filelist 行数一致")


if __name__ == "__main__":
    main()
