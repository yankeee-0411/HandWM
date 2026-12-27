"""Shared DexYCB hand-object renderer used by the PASC condition scripts.

Provides `EdgeRenderer` (camera intrinsics, MANO forward kinematics, YCB meshes
and an EGL offscreen context for one DexYCB clip) plus a few constants. Imported
by `dexycb_mesh_color_gen.py` and `dexycb_sim_v2_cond_gen.py`.

Paths are taken from the environment and are relative to `handwm/` by default:
  DEX_YCB_DIR     raw DexYCB root                        (data/dexycb)
  MANO_MODEL_DIR  directory containing mano/MANO_*.pkl   (../hamer/_DATA/data)
"""
import os
import pickle

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import smplx
import torch
import trimesh
import yaml

DEX_YCB_DIR = os.environ.get("DEX_YCB_DIR", "data/dexycb")
MANO_MODEL_DIR = os.environ.get("MANO_MODEL_DIR", "../hamer/_DATA/data")

# DexYCB ycb_id -> model directory (`_YCB_CLASSES` in the official toolkit)
YCB_CLASSES = {
    1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
    4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
    7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
    10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
    13: "024_bowl", 14: "025_mug", 15: "035_power_drill", 16: "036_wood_block",
    17: "037_scissors", 18: "040_large_marker", 19: "051_large_clamp",
    20: "052_extra_large_clamp", 21: "061_foam_brick",
}

CV2GL = np.diag([1.0, -1.0, -1.0])
H, W = 480, 640
FPS = 15


def load_mano(is_rhand=True):
    # The smplx argument is `is_rhand`; `is_right` is swallowed by **kwargs and always loads the right hand.
    model = smplx.create(MANO_MODEL_DIR, "mano", use_pca=False, num_betas=10,
                         flat_hand_mean=False, is_rhand=is_rhand)
    return model


def load_mano_betas(key):
    calib_dir = os.path.join(DEX_YCB_DIR, key.split("/")[0], key.split("/")[1])
    meta = yaml.safe_load(open(os.path.join(calib_dir, "meta.yml")))
    mano_yml = os.path.join(DEX_YCB_DIR, "calibration",
                            "mano_{}".format(meta["mano_calib"][0]), "mano.yml")
    betas = torch.tensor([yaml.safe_load(open(mano_yml))["betas"]]).float()
    side = meta["mano_sides"][0]
    return betas, side


def load_intrinsics(cam_serial):
    f = os.path.join(DEX_YCB_DIR, "calibration", "intrinsics",
                     "{}_{}x{}.yml".format(cam_serial, W, H))
    return yaml.safe_load(open(f))["color"]


class EdgeRenderer:
    """Per-clip renderer state: camera, MANO hand, YCB meshes and one offscreen GL context."""

    def __init__(self, key):
        self.key = key
        subject, session, cam = key.split("/")
        self.label_dir = os.path.join(DEX_YCB_DIR, subject, session, cam)
        self.meta = yaml.safe_load(
            open(os.path.join(DEX_YCB_DIR, subject, session, "meta.yml")))
        self.intr = load_intrinsics(cam)
        self.betas, side = load_mano_betas(key)
        self.mano = load_mano(is_rhand=(side == "right"))
        self._load_pca_comps(side == "right")
        self.ycb_ids = self.meta["ycb_ids"]
        self.obj_meshes = [
            trimesh.load(os.path.join(DEX_YCB_DIR, "models",
                                      YCB_CLASSES[yid], "textured_simple.obj"),
                         process=False)
            for yid in self.ycb_ids
        ]
        self.renderer = pyrender.OffscreenRenderer(W, H)
        self.camera = pyrender.IntrinsicsCamera(
            fx=self.intr["fx"], fy=self.intr["fy"],
            cx=self.intr["ppx"], cy=self.intr["ppy"])

    def _load_pca_comps(self, is_rhand):
        """Load the MANO PCA basis (`pose_m[3:48]` holds PCA coefficients, not axis-angle)."""
        fn = "MANO_RIGHT.pkl" if is_rhand else "MANO_LEFT.pkl"
        with open(os.path.join(MANO_MODEL_DIR, "mano", fn), "rb") as f:
            P = pickle.load(f, encoding="latin1")
        self.pca_comps = np.array(P["hands_components"])

    def mano_verts(self, pose_m):
        """MANO vertices in the camera frame.

        PCA coefficients are converted to axis-angle first, matching
        `ManoLayer(use_pca=True, ncomps=45)` in the official DexYCB toolkit.
        """
        pm = torch.tensor(pose_m).float()
        hp_aa = torch.tensor(pm[3:48].numpy() @ self.pca_comps).float()
        out = self.mano(global_orient=pm[:3].unsqueeze(0),
                        hand_pose=hp_aa.unsqueeze(0), betas=self.betas,
                        transl=pm[48:51].unsqueeze(0), return_verts=True)
        return out.vertices[0].numpy()

    def obj_verts(self, mesh, pose_y):
        v = np.asarray(mesh.vertices)
        return v @ pose_y[:3, :3].T + pose_y[:3, 3]

    def close(self):
        self.renderer.delete()


def overlay_gt(gt_bgr, color, depth):
    """Paste the rendering over a ground-truth frame wherever depth > 0."""
    m = (depth > 0)[..., None].astype(np.float32)
    out = gt_bgr.astype(np.float32) * (1 - m) + color.astype(np.float32) * m
    return out.astype(np.uint8)
