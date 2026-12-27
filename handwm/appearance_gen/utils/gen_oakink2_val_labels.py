"""OakInk2 val 1600 单位的 DexYCB 兼容 GT 标注（手部指标 + MPJPE 的 labels 提供器）。

对每个 val 单位产 {OUT_ROOT}/{seq}/{serial}/{clip}/labels_{t:06d}.npz（t=0..48 位置索引）:
  joint_2d  (1,21,2) float64  主手像素坐标。坐标系 = 640x480 等效系（x' = x848 * 640/848, y' = y480），
              使 evaluate_metrics_dexycb_hand.py 的固定换算 cx*720/640 / cy*480/480 对 848x480 原生
              坐标数学等价——手部指标脚本零改动。出视野关节 = -1。
  joint_3d  (1,21,3) float32  主手相机系关节（米），无效关节置 0（由 joint_2d 掩码兜住）。
  j3d_rh/j3d_lh (21,3) float32 双手相机系关节（米，无效置 0），evaluate_mpjpe_oakink2.py 双手口径用。
  side      str            主手（rh/lh 有效帧多者，平局取 rh）。
  frame_id  int            该帧的 anno 帧号（PNG 名）。
  kpts_rh/kpts_lh   (21,2) 双手 848x480 原生坐标（供 evaluate_mpjpe_oakink2.py 双手口径）。
  valid_rh/valid_lh (21,)  逐关节有效（z>0 且质心在画面内，同 mano_kpts 判据）。

主手/双手 FK 数学与 scripts/oakink2/oakink2_mano_kpts.py 完全一致（已实证）。
运行（hamer3 环境）:
  python appearance_gen/utils/gen_oakink2_val_labels.py [--limit 8] [--shard_idx 0 --num_shards 1]
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "oakink2"))
from oakink2_mano_kpts import ANNO_ROOT, hand_kpts_world, mano_layer  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oakink2_clips_gen import OAKINK2_DATA_ROOT, parse_units  # noqa: E402

OUT_ROOT = "data/oakink2_val_labels"
IMG_W, IMG_H = 848, 480
N_FRAMES = 49
EVAL_VAL_ROWS = 1600  # val 2000 取前 1600（ordinal）


def unit_frame_ids(seq, serial, clip):
    units_json = os.path.join("data/oakink2_clips", seq, serial, str(clip), "units.json")
    if os.path.exists(units_json):
        return json.load(open(units_json))["frame_ids"]
    pngs = sorted(f for f in os.listdir(os.path.join(OAKINK2_DATA_ROOT, seq, serial)) if f.endswith(".png"))
    block = pngs[clip * N_FRAMES:(clip + 1) * N_FRAMES]  # clip 为 0 基块号
    return [int(os.path.splitext(f)[0]) for f in block]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=OUT_ROOT)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    args = p.parse_args()

    units = [u for u in parse_units() if u[4]][:EVAL_VAL_ROWS]  # val 段前 1600
    units = [u for i, u in enumerate(units) if i % args.num_shards == args.shard_idx]
    if args.limit:
        units = units[:args.limit]
    print("val labels 单位数:", len(units))

    layers = {"rh": mano_layer("rh"), "lh": mano_layer("lh")}
    for k, unit in enumerate(units):
        _, seq, serial, clip, _ = unit
        out_dir = os.path.join(args.out_root, seq, serial, str(clip))
        done = os.path.exists(os.path.join(out_dir, "labels_{:06d}.npz".format(N_FRAMES - 1)))
        if done:
            continue
        anno = pickle.load(open(os.path.join(ANNO_ROOT, seq + ".pkl"), "rb"))
        role = anno["cam_def"][serial]
        frame_ids = unit_frame_ids(seq, serial, clip)
        assert len(frame_ids) == N_FRAMES

        # 全帧双手关节：世界系 -> 相机系 -> 像素
        per_side = {}
        for side in ("rh", "lh"):
            uv_all = np.full((N_FRAMES, 21, 2), -1.0, np.float64)
            cam_all = np.zeros((N_FRAMES, 21, 3), np.float32)
            ok_all = np.zeros((N_FRAMES, 21), bool)
            for t, fid in enumerate(frame_ids):
                pv = anno["raw_mano"].get(fid)
                if pv is None or f"{side}__pose_coeffs" not in pv:
                    continue
                j_w = hand_kpts_world(layers[side],
                                      pv[f"{side}__pose_coeffs"][0].numpy(),
                                      pv[f"{side}__betas"][0].numpy(),
                                      pv[f"{side}__tsl"][0].numpy())
                E = np.asarray(anno["cam_extr"][role][fid], dtype=np.float64)
                K = np.asarray(anno["cam_intr"][role][fid], dtype=np.float64)
                cam = (E @ np.hstack([j_w, np.ones((21, 1))]).T).T[:, :3]
                uv = (K @ cam.T).T[:, :2] / np.clip(cam[:, 2:3], 1e-6, None)
                com = uv.mean(axis=0)
                frame_ok = cam[:, 2].min() > 0 and -50 <= com[0] < IMG_W + 50 and -50 <= com[1] < IMG_H + 50
                jok = (cam[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < IMG_W) & (uv[:, 1] >= 0) & (uv[:, 1] < IMG_H)
                uv_all[t] = uv
                cam_all[t] = cam.astype(np.float32)
                ok_all[t] = jok & frame_ok
            per_side[side] = (uv_all, cam_all, ok_all)

        n_valid = {s: int(per_side[s][2].sum()) for s in ("rh", "lh")}
        main_side = "rh" if n_valid["rh"] >= n_valid["lh"] else "lh"

        os.makedirs(out_dir, exist_ok=True)
        for t, fid in enumerate(frame_ids):
            uv_m, cam_m, ok_m = per_side[main_side]
            j2d = np.full((1, 21, 2), -1.0, np.float64)
            vis = ok_m[t]
            # 640x480 等效系：x 压缩 640/848（y 同为 480 无需换算）
            j2d[0, vis, 0] = uv_m[t, vis, 0] * (640.0 / IMG_W)
            j2d[0, vis, 1] = uv_m[t, vis, 1]
            j3d = np.zeros((1, 21, 3), np.float32)
            j3d[0, vis] = cam_m[t, vis]
            j3d_rh = np.zeros((21, 3), np.float32)
            j3d_lh = np.zeros((21, 3), np.float32)
            j3d_rh[per_side["rh"][2][t]] = per_side["rh"][1][t][per_side["rh"][2][t]]
            j3d_lh[per_side["lh"][2][t]] = per_side["lh"][1][t][per_side["lh"][2][t]]
            np.savez(
                os.path.join(out_dir, "labels_{:06d}.npz".format(t)),
                joint_2d=j2d, joint_3d=j3d,
                side=main_side, frame_id=int(fid),
                kpts_rh=per_side["rh"][0][t].astype(np.float32),
                kpts_lh=per_side["lh"][0][t].astype(np.float32),
                valid_rh=per_side["rh"][2][t], valid_lh=per_side["lh"][2][t],
                j3d_rh=j3d_rh, j3d_lh=j3d_lh,
            )
        if (k + 1) % 50 == 0:
            print("  {}/{}".format(k + 1, len(units)), flush=True)
    print("完成 ->", args.out_root)


if __name__ == "__main__":
    main()
