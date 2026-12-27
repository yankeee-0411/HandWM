"""按 deblur 质量差距排名构建「混合 / 全原始」训练 filelist（B/C 双数据集消融用）。

输入 ranking.csv（rank_deblur_gap_train.py 产物，dz_joint 降序）:
  混合数据集 data/dexycb_train_latents_deblur_mix2560:
    videos/images 列的前 top-N 行用 feather（deblur 后）latents，其余用旧（原始）latents
  全原始数据集 data/dexycb_train_latents_deblur_orig:
    videos/images 全部用旧（原始）latents
  两者的 prompts / controls / control_images / control_masks / struct_targets 列与
  correspondence filelist 完全一致（条件侧不受 GT 选择影响）。

用法（任意有 python 的 env）:
  python appearance_gen/utils/gen_mixed_deblur_filelists.py --orig_only
                          # paper main model: original targets only, needs no deblurring outputs
  python appearance_gen/utils/gen_mixed_deblur_filelists.py --check   # 只查覆盖率
  python appearance_gen/utils/gen_mixed_deblur_filelists.py           # 写两个目录
"""
import argparse
import csv
import os

TOP_DEFAULT = 2560


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranking_csv", default="data/deblur_gap_train/ranking.csv")
    ap.add_argument("--top", type=int, default=TOP_DEFAULT)
    ap.add_argument("--feather_dir", default="data/dexycb_train_latents_feather")
    ap.add_argument("--old_dir", default="data/dexycb_train_latents")
    ap.add_argument("--ctl_dir", default="data/dexycb_train_latents_correspondence")
    ap.add_argument("--out_root", default="data")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--orig_only", action="store_true",
                    help="only write the all-original variant; needs neither ranking.csv nor feather latents")
    args = ap.parse_args()

    # top-N uuid 集合（dz_joint 降序的前 N 个）
    top = set()
    if not args.orig_only:
        with open(args.ranking_csv) as f:
            ranked = [r["uuid"] for r in csv.DictReader(f)]
        top = set(ranked[:args.top])
        print("ranking 覆盖 {} 个 uuid，取 top-{}".format(len(ranked), args.top))

    # Row order is identical in both directories (the feather filelist is derived from old_dir)
    scaffold = args.old_dir if args.orig_only else args.feather_dir
    with open(os.path.join(scaffold, "train_filelist", "videos.txt")) as f:
        stems = [os.path.splitext(os.path.basename(ln.strip()))[0] for ln in f if ln.strip()]
    prompts = [ln.strip() for ln in
               open(os.path.join(scaffold, "train_filelist", "prompts.txt")) if ln.strip()]
    assert len(prompts) == len(stems)

    abs_feather = os.path.abspath(args.feather_dir)
    abs_old = os.path.abspath(args.old_dir)
    abs_ctl = os.path.abspath(args.ctl_dir)
    abs_ref = os.path.abspath(args.old_dir)

    modes = {
        "deblur_mix{}".format(args.top): lambda s, i: s in top,
        "deblur_orig": lambda s, i: False,
    }
    if args.orig_only:
        modes = {"deblur_orig": modes["deblur_orig"]}
    for name, use_feather in modes.items():
        out_dir = os.path.join(args.out_root, "dexycb_train_latents_" + name, "train_filelist")
        missing = {"feather": [], "old": [], "ctl": [], "struct": []}
        for s in stems:
            fe = os.path.join(abs_feather, "video_latents", s + ".pt")
            ol = os.path.join(abs_old, "video_latents", s + ".pt")
            if use_feather(s, 0) and not os.path.exists(fe):
                missing["feather"].append(s)
            if not os.path.exists(ol):
                missing["old"].append(s)
            for sub, key in (("mesh_color_latents", "ctl"), ("control_masks", "ctl")):
                if not os.path.exists(os.path.join(abs_ctl, sub, s + ".pt")):
                    missing[key].append(s)
            if not os.path.exists(os.path.join(abs_ref, "seg_mask_latents", s + ".pt")):
                missing["struct"].append(s)
        n_deblur = sum(1 for s in stems if use_feather(s, 0))
        print("[{}] {} 行: deblur(latent) {} 行 + 原始 {} 行；缺 feather={} old={} ctl={} struct={}".format(
            name, len(stems), n_deblur, len(stems) - n_deblur,
            len(missing["feather"]), len(missing["old"]), len(missing["ctl"]), len(missing["struct"])))
        if args.check:
            continue
        if any(missing[k] for k in missing):
            raise SystemExit("[error] [{}] latents are missing (see counts above); finish encoding first".format(name))
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "videos.txt"), "w") as fv, \
             open(os.path.join(out_dir, "images.txt"), "w") as fi, \
             open(os.path.join(out_dir, "prompts.txt"), "w") as fp, \
             open(os.path.join(out_dir, "controls.txt"), "w") as fc, \
             open(os.path.join(out_dir, "control_images.txt"), "w") as fci, \
             open(os.path.join(out_dir, "control_masks.txt"), "w") as fcm, \
             open(os.path.join(out_dir, "struct_targets.txt"), "w") as fst:
            for i, s in enumerate(stems):
                vdir = abs_feather if use_feather(s, i) else abs_old
                fv.write("{}/video_latents/{}.pt\n".format(vdir, s))
                fi.write("{}/image_latents/{}.pt\n".format(vdir, s))
                fp.write(prompts[i] + "\n")
                fc.write("{}/mesh_color_latents/{}.pt\n".format(abs_ctl, s))
                fci.write("{}/mesh_color_images_latents/{}.pt\n".format(abs_ctl, s))
                fcm.write("{}/control_masks/{}.pt\n".format(abs_ctl, s))
                fst.write("{}/seg_mask_latents/{}.pt\n".format(abs_ref, s))
        print("[{}] 写入 {}（7 列 x {} 行）".format(name, out_dir, len(stems)))


if __name__ == "__main__":
    main()
