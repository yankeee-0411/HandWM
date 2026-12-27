"""Loaders for the DexYCB session layout (meta, calibration, MANO model, frames)."""

import functools
import os
import pickle
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from handwm_interaction.data.conventions import dexycb_quat_to_mujoco


CAPTURE_FPS = 30  # DexYCB capture rate: hardware-synchronised RealSense D415 cameras, 640x480


def load_meta(root, session):
    """meta.yml of one session: ycb_ids, ycb_grasp_ind, serials, extrinsics, mano_calib."""
    with open(os.path.join(root, session, "meta.yml")) as f:
        return yaml.safe_load(f)


def load_mano_pkl(root):
    path = os.path.join(root, "mano_models", "MANO_RIGHT.pkl")
    return pickle.load(open(path, "rb"), encoding="latin1"), path


def frame_dir(data_root, video_root, session, camera, frame):
    """Directory holding frame `frame` of one camera. Frame 0 is read from
    data_root (which may contain first frames only), later frames from
    video_root (the full recording)."""
    return Path(data_root if frame == 0 else video_root) / session / camera


class _TupleSafeLoader(yaml.SafeLoader):
    """The calibration files tag some fields as python/tuple; only that tag is added."""


_TupleSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)


def load_extrinsics(root, calib_date):
    """calib_date is meta['extrinsics'] (e.g. '20200702_151821'); the on-disk
    dir prepends 'extrinsics_'. Returns {'extrinsics': {serial_or_'apriltag':
    (3,4) ndarray [R|t]}, 'master': serial_str}."""
    path = os.path.join(root, "calibration", f"extrinsics_{calib_date}", "extrinsics.yml")
    d = yaml.load(open(path), Loader=_TupleSafeLoader)
    return {
        "extrinsics": {k: np.array(v, dtype=np.float64).reshape(3, 4)
                       for k, v in d["extrinsics"].items()},
        "master": d["master"],
    }


@functools.lru_cache(maxsize=None)
def world_up_hat(root, calib_date):
    """Unit (3,) vector: the true vertical in this calibration's world frame.

    The DexYCB world frame is the optical frame of the calibration's master
    camera and is not gravity aligned. The vertical is the board normal of the
    `apriltag` extrinsics entry (column 2 of [R|t], sign as stored: it points
    away from the table)."""
    up = load_extrinsics(root, calib_date)["extrinsics"]["apriltag"][:, 2]
    return up / np.linalg.norm(up)


def camera_pose_mujoco(root, calib_date, serial):
    """Returns (pos (3,) world meters, quat_wxyz (4,)) for `serial`'s optical
    center, converted from this dataset's OpenCV camera-to-world convention
    (local +Z forward, +Y down) to MuJoCo's camera convention (local -Z
    forward, +Y up) -- NOT the same convention. The conversion is a 180deg
    rotation about the camera's own local X axis: negate columns 1 and 2
    (Y, Z) of R, leave column 0 (X) and the translation unchanged."""
    Rt = load_extrinsics(root, calib_date)["extrinsics"][serial]
    R_cv, t = Rt[:, :3], Rt[:, 3]
    R_mj = R_cv.copy()
    R_mj[:, 1:] *= -1
    quat_wxyz = dexycb_quat_to_mujoco(Rotation.from_matrix(R_mj).as_quat())
    return t, quat_wxyz


def load_intrinsics(root, serial):
    """{'color': {fx, fy, ppx, ppy}, 'depth': {...}} for this camera at 640x480."""
    path = os.path.join(root, "calibration", "intrinsics", f"{serial}_640x480.yml")
    return yaml.load(open(path), Loader=_TupleSafeLoader)
