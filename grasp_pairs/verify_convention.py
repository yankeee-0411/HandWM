#!/usr/bin/env python
"""Verify MANO parameter conventions for grasp_pairs9 hand_sim_trajectory.npz."""
import os
import pickle
import sys

import numpy as np

ROOT = "data/grasp_pairs_x/grasp_pairs9"
MANO_PKL = "../hamer/_DATA/data/mano/MANO_RIGHT.pkl"

case = sys.argv[1] if len(sys.argv) > 1 else "20200709-subject-01_20200709_143211_f57_lift"
cd = os.path.join(ROOT, "cases", case)

import torch
import trimesh
import smplx

with open(MANO_PKL, "rb") as f:
    ds = pickle.load(f, encoding="latin1")
comp = np.array(ds["hands_components"])          # (45,45)
mean = np.array(ds["hands_mean"])                # (45,)

z = np.load(os.path.join(cd, "hand_sim_trajectory.npz"))
pose_m = z["pose_m"][0].astype(np.float32)
full_aa = z["full_joint_axis_angle"][0].astype(np.float32)
betas = z["betas"].astype(np.float32)

# --- check 1: PCA coeffs -> full angles
recon = pose_m[3:48] @ comp.T + mean
print("check1 |coeffs@comp.T+mean - full_aa|: max %.5f mean %.5f" % (np.abs(recon - full_aa).max(), np.abs(recon - full_aa).mean()))

# --- smplx layer: pass hand_pose = full_aa - hand_mean (layer adds pose_mean back)
m = smplx.MANO(model_path=os.path.dirname(MANO_PKL), side="right",
               use_pca=False, flat_hand_mean=False, create_transl=True)
pm = m.pose_mean.detach().cpu().numpy()
print("pose_mean[:3] (should be 0):", pm[:3].round(6), " pose_mean[3:] == mean:", np.allclose(pm[3:], mean, atol=1e-5))

out = m(global_orient=torch.from_numpy(pose_m[:3][None]),
        hand_pose=torch.from_numpy((full_aa - pm[3:])[None]),
        betas=torch.from_numpy(betas[None]),
        transl=torch.from_numpy(pose_m[48:51][None]))
verts = out.vertices[0].detach().cpu().numpy()
joints = out.joints[0].detach().cpu().numpy()
print("verts", verts.shape, "bbox", verts.min(0).round(3), verts.max(0).round(3))
print("wrist joint:", joints[0].round(3))

# --- check 2: hand-object proximity at frame 0
obj = np.load(os.path.join(cd, "sim_object_trajectory.npz"))["traj"][0]
opos, oquat_wxyz = obj[:3], obj[3:]
omesh = trimesh.load(os.path.join(cd, "mesh", "mesh_scaled.obj"), process=False)
R = trimesh.transformations.quaternion_matrix(np.roll(oquat_wxyz, -1))[:3, :3]  # xyzw
ov = omesh.vertices @ R.T + opos
print("obj verts bbox", ov.min(0).round(3), ov.max(0).round(3))
d = np.linalg.norm(verts[:, None, :] - ov[None, ::17, :], axis=2)
print("min hand-obj vertex dist: %.2f cm" % (d.min() * 100))
print("wrist->obj center: %.2f cm" % (np.linalg.norm(joints[0] - opos) * 100))
