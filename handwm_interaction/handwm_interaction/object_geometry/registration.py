"""Metric scale and initial pose P0 from the first observation's masked depth.

The masked depth is back-projected to world coordinates and the generated mesh
(arbitrary canonical frame, non-metric) is registered to this partial cloud by
a trimmed ICP with closed-form similarity updates.
"""
import json

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def backproject_masked_depth(depth_mm, mask, intr_color, R_cam2world, t_cam2world,
                              min_depth_m=0.2, max_depth_m=3.0, mad_k=8.0):
    """Masked depth pixels as world-frame points (M,3), meters.

    depth_mm: (H,W) uint16 depth aligned to the color sensor, so the COLOR
    intrinsics apply. R_cam2world, t_cam2world: this camera's extrinsics
    (OpenCV camera-to-world). Sentinels (0, 65535), a range clamp and a
    median/MAD trim remove depth outliers."""
    depth_mm = np.asarray(depth_mm)
    mask = np.asarray(mask, dtype=bool)
    valid = mask & (depth_mm != 0) & (depth_mm != 65535)
    vs, us = np.where(valid)
    d = depth_mm[vs, us].astype(np.float64) / 1000.0  # -> meters

    range_ok = (d >= min_depth_m) & (d <= max_depth_m)
    us, vs, d = us[range_ok], vs[range_ok], d[range_ok]
    if d.size == 0:
        raise RuntimeError("no valid depth points after sentinel+range filtering")

    med = np.median(d)
    mad = np.median(np.abs(d - med)) + 1e-9
    keep = np.abs(d - med) < mad_k * mad
    us, vs, d = us[keep], vs[keep], d[keep]

    fx, fy, ppx, ppy = intr_color["fx"], intr_color["fy"], intr_color["ppx"], intr_color["ppy"]
    X = (us - ppx) / fx * d
    Y = (vs - ppy) / fy * d
    p_cam = np.stack([X, Y, d], axis=-1)
    return p_cam @ np.asarray(R_cam2world).T + np.asarray(t_cam2world)


def load_generated_mesh(path):
    """Load a generated mesh; a .glb Scene is flattened into one Trimesh."""
    return trimesh.load(path, force="mesh", process=False)


def _pca_axes(points):
    """Returns (centroid, evecs (3,3) with COLUMNS sorted by eigenvalue desc,
    evals sorted desc). evecs[:, 0] is the old _pca_axis's single return."""
    c = points.mean(axis=0)
    centered = points - c
    cov = (centered.T @ centered) / max(len(points) - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    return c, evecs[:, order], evals[order]


def coarse_align(obs_pts, mesh_pts, up_hat=None):
    """Returns (T0 (4,4) mapping mesh-local -> world, diagnostics).

    Rotation is seeded by aligning the mesh's largest-variance principal axis
    with up_hat (the calibrated vertical); scale and translation by the
    centroids and mean radii. The yaw about that axis is not determined, and
    the seed is wrong for objects whose longest axis is not vertical."""
    obs_c = obs_pts.mean(axis=0)
    mesh_c, mesh_evecs, mesh_evals = _pca_axes(mesh_pts)
    mesh_axis = mesh_evecs[:, 0]

    if up_hat is not None:
        obs_axis = np.asarray(up_hat, dtype=np.float64)
        obs_axis = obs_axis / np.linalg.norm(obs_axis)
    else:
        _, obs_evecs, _ = _pca_axes(obs_pts)
        obs_axis = obs_evecs[:, 0]

    rot, _ = Rotation.align_vectors([obs_axis], [mesh_axis])
    R0 = rot.as_matrix()

    mesh_radius = np.linalg.norm(mesh_pts - mesh_c, axis=1).mean()
    obs_radius = np.linalg.norm(obs_pts - obs_c, axis=1).mean()
    s0 = float(obs_radius / max(mesh_radius, 1e-9))

    T0 = np.eye(4)
    T0[:3, :3] = R0 * s0
    T0[:3, 3] = obs_c - s0 * (R0 @ mesh_c)
    diagnostics = {
        "pca_eigval_ratio_mesh": float(mesh_evals[0] / max(mesh_evals[1], 1e-9)),
        "coarse_scale": s0,
    }
    return T0, diagnostics


def refine_similarity_icp(obs_pts, mesh_pts_local, T0, max_iterations=50,
                           trim_fraction=0.1, scale_bounds_factor=3.0):
    """Trimmed similarity ICP from observed points to a fixed mesh sample.

    One cKDTree is built over `mesh_pts_local`. Each iteration maps the
    observed points into the mesh frame with the inverse of the current
    transform, matches them to mesh samples (observation -> mesh only, since
    the observation is partial), drops the worst `trim_fraction` and solves a
    closed-form (Umeyama) similarity update. An update whose scale leaves
    [s0 / scale_bounds_factor, s0 * scale_bounds_factor] or is non-finite is
    rejected as a whole; the lowest-cost transform seen is returned."""
    tree = cKDTree(mesh_pts_local)
    T = T0.copy()
    best_T, best_cost, best_diag = T0.copy(), float("inf"), None
    s0 = float(np.cbrt(max(np.linalg.det(T0[:3, :3]), 1e-12)))
    lo, hi = s0 / scale_bounds_factor, s0 * scale_bounds_factor

    for it in range(max_iterations):
        R = T[:3, :3]
        s = float(np.cbrt(max(np.linalg.det(R), 1e-12)))
        Rn = R / s
        t = T[:3, 3]
        obs_in_local = (obs_pts - t) @ Rn / s  # T^-1(obs_pts)

        dist, idx = tree.query(obs_in_local)
        keep_n = max(int(len(dist) * (1 - trim_fraction)), 10)
        thresh = np.partition(dist, keep_n - 1)[keep_n - 1]
        weights = (dist <= thresh).astype(np.float64)

        matrix, _, cost = trimesh.registration.procrustes(
            mesh_pts_local[idx], obs_pts, weights=weights,
            reflection=False, translation=True, scale=True, return_cost=True,
        )

        s_new = float(np.cbrt(max(np.linalg.det(matrix[:3, :3]), 1e-12)))
        valid = np.isfinite(matrix).all() and np.isfinite(cost) and (lo <= s_new <= hi)
        if not valid:
            continue  # reject the whole iteration, keep exploring from T

        T = matrix
        abs_thresh = max(0.01, 0.1 * s0)
        diagnostics = {
            "icp_iterations": it + 1, "icp_cost": float(cost),
            "icp_inlier_fraction": float(weights.mean()),
            "icp_median_residual_m": float(np.median(dist[weights.astype(bool)])),
            "icp_close_fraction_abs": float(np.mean(dist <= abs_thresh)),
            "icp_abs_close_threshold_m": abs_thresh,
        }
        if cost < best_cost:
            best_cost, best_T, best_diag = cost, T.copy(), diagnostics

    if best_diag is None:
        # Every iteration was rejected -- return the seed untouched with
        # diagnostics that make the failure legible to the caller instead of
        # silently looking like a converged (but wrong) result.
        abs_thresh = max(0.01, 0.1 * s0)
        best_diag = {"icp_iterations": 0, "icp_cost": float("inf"),
                      "icp_inlier_fraction": 0.0, "icp_median_residual_m": float("inf"),
                      "icp_close_fraction_abs": 0.0, "icp_abs_close_threshold_m": abs_thresh}
    return best_T, best_diag


def check_registration_diagnostics(diagnostics, max_residual_m=0.1,
                                    min_abs_inlier_fraction=0.3,
                                    max_seed_translation_delta_m=0.5):
    """Registration quality gates. Returns (ok, reason).

    Uses the absolute, scale-relative icp_close_fraction_abs; the trimmed
    icp_inlier_fraction is ~0.9 by construction and cannot detect failure."""
    residual = diagnostics.get("icp_median_residual_m")
    if residual is None or not np.isfinite(residual):
        return False, "icp_median_residual_m missing or non-finite"
    if residual > max_residual_m:
        return False, f"icp_median_residual_m={residual:.4g}m exceeds {max_residual_m}m"

    close_frac = diagnostics.get("icp_close_fraction_abs")
    if close_frac is not None and close_frac < min_abs_inlier_fraction:
        return False, (f"icp_close_fraction_abs={close_frac:.3f} below "
                        f"{min_abs_inlier_fraction} -- too few points close to the fitted mesh")

    delta = diagnostics.get("seed_translation_delta_m")
    if delta is not None and delta > max_seed_translation_delta_m:
        return False, (f"final pose is {delta:.3f}m from its coarse seed, "
                        f"exceeding {max_seed_translation_delta_m}m")

    return True, None


def estimate_pose(mesh_local, obs_pts_world, up_hat=None, n_mesh_samples=25000,
                   max_iterations=50, trim_fraction=0.1, min_valid_points=200,
                   sample_seed=0):
    """Register a canonical-frame mesh to the observed partial point cloud.

    Returns (mesh_scaled, pose_y0, diagnostics): the input mesh with only the
    solved scale applied; the initial pose [qx,qy,qz,qw, x,y,z] in DexYCB's
    pose_y convention; and the registration diagnostics. Raises RuntimeError on
    too few points or if the quality gates fail."""
    if len(obs_pts_world) < min_valid_points:
        raise RuntimeError(
            f"only {len(obs_pts_world)} valid observed points (need >= {min_valid_points}) "
            "-- likely heavy occlusion or a segmentation problem in the initial frame")

    mesh_pts_local, _ = trimesh.sample.sample_surface(mesh_local, n_mesh_samples, seed=sample_seed)

    T0, coarse_diag = coarse_align(obs_pts_world, mesh_pts_local, up_hat=up_hat)
    T, icp_diag = refine_similarity_icp(
        obs_pts_world, mesh_pts_local, T0,
        max_iterations=max_iterations, trim_fraction=trim_fraction)

    s = float(np.cbrt(max(np.linalg.det(T[:3, :3]), 1e-12)))
    R_raw = T[:3, :3] / s
    U, _, Vt = np.linalg.svd(R_raw)
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    R = U @ Vt
    t = T[:3, 3]

    mesh_scaled = mesh_local.copy()
    mesh_scaled.apply_scale(s)

    quat_xyzw = Rotation.from_matrix(R).as_quat()
    pose_y0 = np.concatenate([quat_xyzw, t]).astype(np.float64)

    seed_delta = float(np.linalg.norm(T[:3, 3] - T0[:3, 3]))
    diagnostics = {**coarse_diag, **icp_diag, "final_scale": s,
                   "seed_translation_delta_m": seed_delta,
                   "n_obs_points": int(len(obs_pts_world)),
                   "n_mesh_samples": int(n_mesh_samples)}

    ok, reason = check_registration_diagnostics(diagnostics)
    diagnostics["registration_ok"] = ok
    if not ok:
        raise RuntimeError(f"registration sanity check failed: {reason} | diagnostics={diagnostics}")

    return mesh_scaled, pose_y0, diagnostics


def validate_object(folder, mesh_path=None, pose_path=None):
    """Sanity checks on a registered object directory; returns its diagnostics."""
    diagnostics = json.loads((folder / "pose_estimation_diagnostics.json").read_text())
    ok, reason = check_registration_diagnostics(diagnostics)
    if not ok:
        raise ValueError(f"object registration failed sanity check: {reason}")
    pose = np.load(pose_path or folder / "estimated_pose_y0.npy")
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("invalid estimated object pose")
    if not np.isclose(np.linalg.norm(pose[:4]), 1, atol=1e-3):
        raise ValueError("invalid estimated object quaternion")
    mesh = trimesh.load(mesh_path or folder / "mesh_scaled.obj", force="mesh", process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("empty or nonfinite reconstructed object mesh")
    return diagnostics
