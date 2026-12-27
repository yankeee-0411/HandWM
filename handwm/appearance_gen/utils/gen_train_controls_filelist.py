"""生成 DexYCB 训练集 Correspondence 推理用的 controls.txt（唯一控制流 = mesh_color）。

只补推理缺的一列：按 data/dexycb_train_filelist/videos.txt 行序，逐行映射
  data/dexycb_videos/{key}/video.mp4 -> data/dexycb_mesh_color/{key}/mesh_color.mp4
写相对路径（与 data/dexycb_val_filelist/controls.txt 格式一致），不改写任何现有列。

前置校验（列间靠行序对齐，training/dataset.py 对各列独立过滤空行，单空行会静默错位；
短于 49 帧的 mesh_color 会在 decord 处炸掉整个分片，故必须在生成前查）:
  videos.txt 与既有列行数一致、无空行，且每个 mesh_color.mp4 存在。

用法（任意有 python 的 env）:
  python appearance_gen/utils/gen_train_controls_filelist.py --check    # 只检查覆盖率，不写文件
  python appearance_gen/utils/gen_train_controls_filelist.py            # 写 controls.txt
"""
import argparse
import os


def cam_key(video_line):
    """data/dexycb_videos/{key}/video.mp4 -> key。"""
    p = video_line.strip().replace("data/dexycb_videos/", "")
    return p.rsplit("/", 1)[0]


def read_col(path):
    with open(path) as f:
        return [ln.rstrip("\n") for ln in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filelist_dir", default="data/dexycb_train_filelist")
    ap.add_argument("--mesh_color_root", default="data/dexycb_mesh_color")
    ap.add_argument("--check", action="store_true", help="只检查覆盖率，不写文件")
    args = ap.parse_args()

    raw = {name: read_col(os.path.join(args.filelist_dir, f"{name}.txt"))
           for name in ("videos", "prompts", "depths", "labels",
                        "tracking", "normals")}
    for name, lines in raw.items():
        blank = [i for i, ln in enumerate(lines) if not ln.strip()]
        assert not blank, f"{name}.txt 存在空行(行号 {blank[:5]})，会与其他列错位"
    n = len(raw["videos"])
    assert all(len(lines) == n for lines in raw.values()), \
        {name: len(lines) for name, lines in raw.items()}

    keys = [cam_key(ln) for ln in raw["videos"]]
    missing = [k for k in keys
               if not os.path.exists(os.path.join(args.mesh_color_root, k, "mesh_color.mp4"))]
    print(f"[train] {n} 个样本: mesh_color.mp4 缺 {len(missing)}")
    if missing[:5]:
        print(f"[train] 缺失样例: {missing[:5]}")

    if args.check:
        return
    out = os.path.join(args.filelist_dir, "controls.txt")
    with open(out, "w") as f:
        for k in keys:
            f.write(f"{args.mesh_color_root}/{k}/mesh_color.mp4\n")
    print(f"[train] 写入 {out}（{n} 行）")


if __name__ == "__main__":
    main()
