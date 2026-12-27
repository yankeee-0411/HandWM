"""OakInk2 train/val filelist 生成（行序 = oakink2_videos.txt，前 3000 train / 后 2000 val，评测取 val 前 1600）。

产物（全部**仓库相对路径**，杜绝 dexycb filelist 绝对路径迁移问题）:
  data/oakink2_train_latents/train_filelist/{prompts,videos,images,controls,control_images,control_masks,struct_targets}.txt
      3000 行，路径指向 data/oakink2_train_latents/ 下各流（uuid 化），由 units_index.jsonl 对齐
  data/oakink2_train_latents/train_filelist_smoke/*.txt   同结构，仅前 N 个 train 单位（smoke 训练用）
  data/oakink2_val_filelist/{prompts,videos,controls}.txt          E5 correspondence 推理（val 前 1600）
  data/oakink2_val_filelist/comb_{prompts,videos,depths,seg_masks,hand_keypoints}.txt   E4 官方权重推理
  data/oakink2_val_filelist/{labels.txt,gt_videos.txt}             手部指标/MPJPE 的 GT 提供器

运行（本机，无 GPU 依赖）:
  python appearance_gen/utils/gen_oakink2_filelists.py [--train_smoke 8] [--val_limit 1600]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oakink2_clips_gen import parse_units  # noqa: E402

PROMPT_JSONL = "oakink2_prompt.jsonl"
LATENTS_DIR = "data/oakink2_train_latents"
CLIPS_ROOT = "data/oakink2_clips"
MESH_COLOR_ROOT = "data/oakink2_mesh_color"
COND_SEG_ROOT = "data/oakink2_cond/processed_seg_mask"
COND_HAND_ROOT = "data/oakink2_cond/processed_hand_keypoints"
COND_DEPTH_ROOT = "data/oakink2_cond/processed_depth"
VAL_LABELS_ROOT = "data/oakink2_val_labels"
VAL_FILELIST = "data/oakink2_val_filelist"
TRAIN_ROWS = 3000


def load_index():
    """-> (idx, from_fallback)。units_index.jsonl（encode 产物）缺失时退回确定性 uuid
    （与 encode_oakink2_latents.unit_uuid 同式），仅用于提前生成 E4 的 val filelist——
    E5 训练前仍须完成 encode 并用真实 index 重跑本脚本。"""
    path = os.path.join(LATENTS_DIR, "units_index.jsonl")
    idx = {}
    if not os.path.exists(path):
        import uuid as uuid_mod
        print("[warn] units_index.jsonl 不存在：uuid 按确定性规则重算，仅写 val 列（E4 用）；"
              "E5 训练前必须先跑 encode_oakink2_latents.py 再重跑本脚本出 train 列")
        for u in parse_units():
            rel = "{}/{}/{}".format(u[1], u[2], u[3])
            uuid = str(uuid_mod.uuid5(uuid_mod.NAMESPACE_URL, "oakink2-pam:" + rel))
            idx[(u[1], u[2], u[3])] = dict(uuid=uuid, rel=rel, seq=u[1], serial=u[2],
                                           clip=u[3], row=u[0], is_val=u[4])
        return idx, True
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                idx[(rec["seq"], rec["serial"], rec["clip"])] = rec
    return idx, False


def load_captions():
    caps = {}
    with open(PROMPT_JSONL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # caption 内部换行会破坏 prompts.txt 行对齐（3863/5000 含换行），全部压成单行
            caps[rec["video_path"]] = " ".join(rec["response"].split())
    return caps


def write_col(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote {} ({} 行)".format(path, len(lines)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_smoke", type=int, default=0, help="额外生成前 N 个 train 单位的 smoke filelist")
    p.add_argument("--val_limit", type=int, default=1600, help="val 评测单位数（官方口径 1600）")
    args = p.parse_args()

    units = parse_units()
    train_units = [u for u in units if not u[4]]
    val_units = [u for u in units if u[4]][:args.val_limit]
    idx, from_fallback = load_index()
    caps = load_captions()

    # ---------- train（correspondence 7 列，uuid 对齐） ----------
    cols = {"prompts": [], "videos": [], "images": [], "controls": [],
            "control_images": [], "control_masks": [], "struct_targets": []}
    if from_fallback:
        print("[skip] fallback 模式：跳过 train 列（latents 未编码）")
    else:
        missing_idx = [u for u in train_units if (u[1], u[2], u[3]) not in idx]
        if missing_idx:
            raise SystemExit("units_index.jsonl 缺 {} 个 train 单位，请先跑 encode_oakink2_latents.py".format(len(missing_idx)))
        for u in train_units:
            rec = idx[(u[1], u[2], u[3])]
            uuid = rec["uuid"]
            rel = "{}/{}/{}".format(u[1], u[2], u[3])
            # prompts 列在 --load_tensors 训练里被 torch.load 为 prompt-embed 张量:
            # 必须指向 prompt_embeds/<uuid>.pt（T5 编码产物），不是 captions 参考
            # 文件 prompts/<uuid>.txt（前者由 encode_oakink2_latents.py 同步产出）。
            cols["prompts"].append("{}/prompt_embeds/{}.pt".format(LATENTS_DIR, uuid))
            cols["videos"].append("{}/video_latents/{}.pt".format(LATENTS_DIR, uuid))
            cols["images"].append("{}/image_latents/{}.pt".format(LATENTS_DIR, uuid))
            cols["controls"].append("{}/mesh_color_latents/{}.pt".format(LATENTS_DIR, uuid))
            cols["control_images"].append("{}/mesh_color_images_latents/{}.pt".format(LATENTS_DIR, uuid))
            cols["control_masks"].append("{}/control_masks/{}.pt".format(LATENTS_DIR, uuid))
            cols["struct_targets"].append("{}/seg_mask_latents/{}.pt".format(LATENTS_DIR, uuid))
        for name, lines in cols.items():
            write_col(os.path.join(LATENTS_DIR, "train_filelist", name + ".txt"), lines)

        if args.train_smoke:
            for name, lines in cols.items():
                write_col(os.path.join(LATENTS_DIR, "train_filelist_smoke", name + ".txt"),
                          lines[:args.train_smoke])

    # ---------- val（前 1600，行序对齐） ----------
    v_prompts, v_videos, v_controls = [], [], []
    c_prompts, c_videos, c_depths, c_segs, c_hands = [], [], [], [], []
    v_labels, v_gt = [], []
    n_miss = 0
    for u in val_units:
        rel = "{}/{}/{}".format(u[1], u[2], u[3])
        gt_mp4 = os.path.join(CLIPS_ROOT, rel, "video.mp4")
        mc_mp4 = os.path.join(MESH_COLOR_ROOT, rel, "mesh_color.mp4")
        seg_mp4 = os.path.join(COND_SEG_ROOT, rel, "output_seg.mp4")
        hand_mp4 = os.path.join(COND_HAND_ROOT, rel, "output_hand.mp4")
        dep_mp4 = os.path.join(COND_DEPTH_ROOT, rel, "masked_color.mp4")
        cap = caps.get(gt_mp4)
        if cap is None:
            n_miss += 1
            cap = ""
        v_prompts.append(cap)
        v_videos.append(gt_mp4)
        v_controls.append(mc_mp4)
        c_prompts.append(cap)
        c_videos.append(gt_mp4)
        c_depths.append(dep_mp4)
        c_segs.append(seg_mp4)
        c_hands.append(hand_mp4)
        v_labels.append(os.path.join(VAL_LABELS_ROOT, rel))
        v_gt.append(gt_mp4)
    if n_miss:
        print("[warn] {} 个 val 单位缺 caption（prompts 列写空串，先补 run_caption_oakink2.sh 再重新生成）".format(n_miss))

    write_col(os.path.join(VAL_FILELIST, "prompts.txt"), v_prompts)
    write_col(os.path.join(VAL_FILELIST, "videos.txt"), v_videos)
    write_col(os.path.join(VAL_FILELIST, "controls.txt"), v_controls)
    write_col(os.path.join(VAL_FILELIST, "comb_prompts.txt"), c_prompts)
    write_col(os.path.join(VAL_FILELIST, "comb_videos.txt"), c_videos)
    write_col(os.path.join(VAL_FILELIST, "comb_depths.txt"), c_depths)
    write_col(os.path.join(VAL_FILELIST, "comb_seg_masks.txt"), c_segs)
    write_col(os.path.join(VAL_FILELIST, "comb_hand_keypoints.txt"), c_hands)
    write_col(os.path.join(VAL_FILELIST, "labels.txt"), v_labels)
    write_col(os.path.join(VAL_FILELIST, "gt_videos.txt"), v_gt)
    print("\n完成：train={} smoke={} val={}（前 {} 行为评测口径）".format(
        len(train_units), args.train_smoke, len(val_units), args.val_limit))


if __name__ == "__main__":
    main()
