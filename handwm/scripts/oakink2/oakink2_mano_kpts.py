"""OakInk2 官方标注 -> 逐帧双手 2D 关键点缓存（21x2，848x480 像素系）。

解析约定（经物体位姿投影 + 手部叠加双重实证，与官方 seg_3d.py 一致）：
  raw_mano[帧号] 的 rh/lh__pose_coeffs 为 (16,4) 四元数 [w,x,y,z]（README 文档约定）；
  MANO 前向（flat_hand_mean=True，等价 manotorch center_idx=0）后 root 关节归零、
  加 tsl 得世界系关节；cam_extr 正向 world->cam，cam_intr 投影像素。
  这与 gen_hand_seg_oakink2.py 的 load_hand_data 语义相同（OpenPose 序 21 关节）。

输出 {EXP}/oakink2/mano_kpts/{idx:04d}.npz: kpts_rh/kpts_lh (81,21,2) float32、
  valid_rh/valid_lh (81,) bool（投影 z>0 且质心在画面内）。

用法（hamer3 env）:
  python scripts/oakink2/oakink2_mano_kpts.py [--limit 20]
"""
import argparse
import json
import os
import pickle
import sys

import cv2  # noqa: F401
import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, "../hamer")
from hamer.models.mano_wrapper import MANO  # noqa: E402

MANO_DIR = "../hamer/_DATA/data/mano"
ANNO_ROOT = "data/OakInk-v2/anno_preview"
EXP_ROOT = "eval_res/speed_deblur_crossdata"
IMG_W, IMG_H = 848, 480


def mano_layer(side):
    return MANO(MANO_DIR, is_rhand=(side == "rh"), use_pca=False, flat_hand_mean=True)


def hand_kpts_world(layer, pose_coeffs, betas, tsl):
    """(16,4) wxyz + (10,) + (3,) -> (21,3) 世界系。"""
    q = pose_coeffs.astype(np.float64)[:, [1, 2, 3, 0]]  # wxyz -> scipy xyzw
    R = Rotation.from_quat(q).as_matrix()
    with torch.no_grad():
        out = layer(
            betas=torch.tensor(betas[None], dtype=torch.float32),
            global_orient=torch.tensor(R[:1][None], dtype=torch.float32),
            hand_pose=torch.tensor(R[1:][None], dtype=torch.float32),
            pose2rot=False,
        )
    j = out.joints[0].numpy()
    return j - j[:1] + tsl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="oakink2")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    args = p.parse_args()

    ds_dir = os.path.join(EXP_ROOT, args.dataset)
    rows = [json.loads(ln) for ln in open(os.path.join(ds_dir, "manifest.jsonl")) if ln.strip()]
    if args.limit:
        rows = rows[: args.limit]
    rows = rows[args.shard_idx:: args.num_shards]
    out_dir = os.path.join(ds_dir, "mano_kpts")
    os.makedirs(out_dir, exist_ok=True)

    layers = {"rh": mano_layer("rh"), "lh": mano_layer("lh")}
    n_done = 0
    for k, row in enumerate(rows):
        out_fp = os.path.join(out_dir, f"{row['idx']:04d}.npz")
        if os.path.exists(out_fp):
            continue
        seqname, serial = row["id"].split("/")
        anno = pickle.load(open(f"{ANNO_ROOT}/{seqname}.pkl", "rb"))
        role = anno["cam_def"][serial]
        pngs = sorted(int(f[:6]) for f in os.listdir(row["png_dir"]) if f.endswith(".png"))
        assert len(pngs) == row["n_frames"]
        sids = row["frame_indices"]

        res = {}
        for side in ("rh", "lh"):
            kpts = np.full((len(sids), 21, 2), np.nan, dtype=np.float32)
            valid = np.zeros(len(sids), dtype=bool)
            for i, si in enumerate(sids):
                fid = pngs[si]
                pv = anno["raw_mano"][fid]
                j = hand_kpts_world(layers[side], pv[f"{side}__pose_coeffs"][0].numpy(),
                                    pv[f"{side}__betas"][0].numpy(),
                                    pv[f"{side}__tsl"][0].numpy())
                E, K = anno["cam_extr"][role][fid], anno["cam_intr"][role][fid]
                cam = (E @ np.hstack([j, np.ones((len(j), 1))]).T).T[:, :3]
                uv = (K @ cam.T).T[:, :2] / np.clip(cam[:, 2:3], 1e-6, None)
                com = uv.mean(axis=0)
                ok = cam[:, 2].min() > 0 and -50 <= com[0] < IMG_W + 50 and -50 <= com[1] < IMG_H + 50
                kpts[i] = uv
                valid[i] = bool(ok)
            res[f"kpts_{side}"] = kpts
            res[f"valid_{side}"] = valid
        np.savez(out_fp, **res)
        n_done += 1
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(rows)}", flush=True)
    print(f"完成：新产出 {n_done}，共 {len(rows)} -> {out_dir}")


if __name__ == "__main__":
    main()
