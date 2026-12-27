"""Format conventions of DexYCB poses.

DexYCB quaternions are scalar-last (qx, qy, qz, qw), as in scipy; MuJoCo
quaternions are scalar-first (qw, qx, qy, qz). pose_m[3:48] are 45 MANO PCA
coefficients (not axis-angle) relative to the `hands_components` basis of
MANO_RIGHT.pkl.
"""

import numpy as np


def dexycb_quat_to_mujoco(quat_xyzw):
    """(..., 4) scalar-last (qx,qy,qz,qw) -> (..., 4) scalar-first (qw,qx,qy,qz)."""
    quat_xyzw = np.asarray(quat_xyzw)
    qx, qy, qz, qw = np.moveaxis(quat_xyzw, -1, 0)
    return np.stack([qw, qx, qy, qz], axis=-1)


def pca_to_axis_angle(pca_coeffs, hands_components):
    """pose_m[3:48] (..., 45) PCA coeffs -> (..., 45) axis-angle, via the MANO pkl's basis."""
    return np.asarray(pca_coeffs) @ np.asarray(hands_components)


def split_pose_m(pose_m):
    """pose_m (..., 51) -> (global_orient (...,3), pca_coeffs (...,45), transl (...,3))."""
    pose_m = np.asarray(pose_m)
    return pose_m[..., 0:3], pose_m[..., 3:48], pose_m[..., 48:51]
