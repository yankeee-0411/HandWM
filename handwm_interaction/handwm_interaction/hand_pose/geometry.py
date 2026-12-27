"""Calibrated camera geometry, independent of the hand model. Units: meters and pixels."""
import numpy as np
from scipy.optimize import least_squares


def project(points, intr):
    points = np.asarray(points)
    xy = points[..., :2] / points[..., 2:3]
    return xy * [intr["fx"], intr["fy"]] + [intr["ppx"], intr["ppy"]]


def fit_translation(joints, pixels, intr, initial, max_residual_px=15.0):
    """Fixed articulation/orientation, robust full-perspective translation fit."""
    joints, pixels = np.asarray(joints, float), np.asarray(pixels, float)
    valid = np.isfinite(joints).all(1) & np.isfinite(pixels).all(1)
    if valid.sum() < 6:
        raise ValueError("translation fit requires six finite correspondences")
    joints, pixels = joints[valid], pixels[valid]
    lower_z = max(0.01, -joints[:, 2].min() + 0.01)
    initial = np.asarray(initial, float).copy()
    initial[2] = max(initial[2], lower_z + 0.001)
    result = least_squares(lambda t: (project(joints + t, intr) - pixels).ravel(),
                           initial, bounds=([-np.inf, -np.inf, lower_z], [np.inf]*3),
                           loss="huber", f_scale=3.0, max_nfev=100)
    residual = np.linalg.norm(project(joints + result.x, intr) - pixels, axis=1)
    if not result.success or not np.isfinite(result.x).all() or np.median(residual) > max_residual_px:
        raise ValueError("translation fit failed reprojection check")
    return result.x, float(np.median(residual))
