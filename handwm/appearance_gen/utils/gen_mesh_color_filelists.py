"""生成 Correspondence 管线的 filelist（唯一控制流 = mesh_color）。

产出（均为新文件，不改写现有 filelist，避免旧训练脚本语义被静默改变）:
  data/dexycb_train_latents_correspondence/train_filelist/
    videos.txt images.txt prompts.txt   —— 逐行复制 feather filelist（deblur GT 目标）
    controls.txt control_images.txt control_masks.txt —— 指向 mesh_color latents / masks
    struct_targets.txt                  —— 指向既有 seg_mask_latents（L_struct 对齐目标）
  data/dexycb_val_filelist/controls.txt —— 按 videos.txt 顺序指向 mesh_color.mp4（eval 在线编码用）

运行（任意有 python 的 env）:
  python appearance_gen/utils/gen_mesh_color_filelists.py            # 全部生成（缺文件的行仍写入并 warn）
  python appearance_gen/utils/gen_mesh_color_filelists.py --val_only # 只写 val controls.txt（推理用）
  python appearance_gen/utils/gen_mesh_color_filelists.py --check    # 只检查覆盖率，不写文件
"""
import argparse
import os


def cam_key(video_line):
    """data/dexycb_videos/{key}/video.mp4 -> key。"""
    p = video_line.strip().replace("data/dexycb_videos/", "")
    return p.rsplit("/", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feather_filelist_dir", default="data/dexycb_train_latents_feather/train_filelist",
                    help="videos/images/prompts 三列的来源")
    ap.add_argument("--ref_latents_dir", default="data/dexycb_train_latents",
                    help="seg_mask_latents（L_struct 目标）所在目录")
    ap.add_argument("--control_latents_dir", default="data/dexycb_train_latents_correspondence",
                    help="mesh_color latents / masks 所在目录")
    ap.add_argument("--out_dir", default="data/dexycb_train_latents_correspondence/train_filelist")
    ap.add_argument("--val_filelist_dir", default="data/dexycb_val_filelist")
    ap.add_argument("--mesh_color_root", default="data/dexycb_mesh_color")
    ap.add_argument("--check", action="store_true", help="只检查覆盖率，不写文件")
    ap.add_argument("--val_only", action="store_true",
                    help="only write the validation controls.txt (no training latents needed)")
    args = ap.parse_args()

    if not args.val_only:
        write_train_filelists(args)
    write_val_controls(args)


def write_train_filelists(args):
    # 1) 训练 filelist：按 feather videos.txt 的 stem 顺序
    with open(os.path.join(args.feather_filelist_dir, "videos.txt")) as f:
        stems = [os.path.splitext(os.path.basename(ln.strip()))[0] for ln in f if ln.strip()]

    def exists(sub, s):
        return os.path.exists(os.path.join(args.control_latents_dir, sub, f"{s}.pt"))

    missing_ctl = [s for s in stems if not exists("mesh_color_latents", s)]
    missing_tgt = [s for s in stems
                   if not os.path.exists(os.path.join(args.ref_latents_dir, "seg_mask_latents", f"{s}.pt"))]
    print(f"[train] {len(stems)} 个样本: mesh_color latents 缺 {len(missing_ctl)}, seg_mask latents 缺 {len(missing_tgt)}")
    if missing_ctl[:5]:
        print(f"[train] mesh_color 缺失样例: {missing_ctl[:5]}")

    if not args.check:
        os.makedirs(args.out_dir, exist_ok=True)
        cols = {}
        for name in ("videos", "images", "prompts"):
            with open(os.path.join(args.feather_filelist_dir, f"{name}.txt")) as f:
                cols[name] = [ln.strip() for ln in f if len(ln.strip()) > 0]
            assert len(cols[name]) == len(stems), f"{name}.txt 行数与 videos.txt 不一致"
        abs_ctl = os.path.abspath(args.control_latents_dir)
        abs_ref = os.path.abspath(args.ref_latents_dir)
        for s in stems:
            cols.setdefault("controls", []).append(f"{abs_ctl}/mesh_color_latents/{s}.pt")
            cols.setdefault("control_images", []).append(f"{abs_ctl}/mesh_color_images_latents/{s}.pt")
            cols.setdefault("control_masks", []).append(f"{abs_ctl}/control_masks/{s}.pt")
            cols.setdefault("struct_targets", []).append(f"{abs_ref}/seg_mask_latents/{s}.pt")
        for name, lines in cols.items():
            with open(os.path.join(args.out_dir, f"{name}.txt"), "w") as f:
                f.write("\n".join(lines) + "\n")
        print(f"[train] 写入 {args.out_dir}/ 共 {len(cols)} 列 x {len(stems)} 行")


def write_val_controls(args):
    # 2) val filelist：按 videos.txt 顺序指向 mesh_color.mp4
    with open(os.path.join(args.val_filelist_dir, "videos.txt")) as f:
        val_keys = [cam_key(ln) for ln in f if ln.strip()]
    missing_val = [k for k in val_keys
                   if not os.path.exists(os.path.join(args.mesh_color_root, k, "mesh_color.mp4"))]
    print(f"[val] {len(val_keys)} 个样本: mesh_color.mp4 缺 {len(missing_val)}")
    if missing_val[:5]:
        print(f"[val] 缺失样例: {missing_val[:5]}")

    if not args.check:
        with open(os.path.join(args.val_filelist_dir, "controls.txt"), "w") as f:
            for k in val_keys:
                f.write(f"{args.mesh_color_root}/{k}/mesh_color.mp4\n")
        print(f"[val] 写入 {args.val_filelist_dir}/controls.txt（{len(val_keys)} 行）")


if __name__ == "__main__":
    main()
