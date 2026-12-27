"""Registration: well-formed, reproducible output, quality gates, and the known
rotation limitation (expected failure)."""
import unittest

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from handwm_interaction.object_geometry.registration import check_registration_diagnostics, estimate_pose


def _make_asymmetric_mesh():
    """An L-shaped compound of two boxes (thickness z=0.04 throughout, the
    global shortest extent) -- a plain box has 180deg rotational symmetries
    that would leave yaw genuinely ambiguous even for a perfect algorithm;
    the second arm here is a large (not small/trimmable-away) fraction of
    total surface area so the shape has one clear correct orientation."""
    arm1 = trimesh.creation.box(extents=[0.24, 0.06, 0.04])
    arm2 = trimesh.creation.box(extents=[0.06, 0.16, 0.04])
    arm2.apply_translation([(0.24 - 0.06) / 2.0, (0.16 + 0.06) / 2.0, 0.0])
    return trimesh.util.concatenate([arm1, arm2])


def _rotation_angle_deg(Ra, Rb):
    rel = Rotation.from_matrix(np.asarray(Ra).T @ np.asarray(Rb))
    return float(np.degrees(np.abs(rel.magnitude())))


def _synthetic_case(seed_axis_matches_truth, seed=0):
    """seed_axis_matches_truth=True: ground truth has the mesh's LARGEST
    extent (local x, roughly -- arm1 dominates) vertical -- the case
    coarse_align's largest-variance-axis seed is AT LEAST looking in the
    right place (an upright can, e.g.). seed_axis_matches_truth=False:
    ground truth has the SHORTEST extent (local z, thickness) vertical
    instead -- "resting on its largest face," the common real configuration
    for a box/bottle/banana/mug/drill -- which the seed does not look for at
    all. Even in the True case, yaw about the vertical axis is NOT
    guaranteed recovered (see module docstring)."""
    rng = np.random.default_rng(seed)
    up_hat = np.array([0.0, 0.0, 1.0])
    if seed_axis_matches_truth:
        R_rest = Rotation.from_euler("y", -90, degrees=True)  # local x -> world z
        up_axis_local = np.array([1.0, 0.0, 0.0])
    else:
        R_rest = Rotation.identity()  # local z -> world z (already aligned)
        up_axis_local = np.array([0.0, 0.0, 1.0])
    R_true = (Rotation.from_rotvec(np.deg2rad(63.0) * up_hat) * R_rest).as_matrix()
    assert np.allclose(R_true @ up_axis_local, up_hat, atol=1e-9)
    s_true = 0.8
    t_true = np.array([1.2, -0.4, 0.6])

    mesh_local = _make_asymmetric_mesh()
    pts_local, _ = trimesh.sample.sample_surface(mesh_local, 20000, seed=1)
    pts_world = (s_true * (R_true @ pts_local.T)).T + t_true
    # A random (not camera-facing-culled) subset stands in for a partial
    # observation -- directional culling risks an accidental view-dependent
    # ambiguity for a compound shape like this one, which is a real but
    # separate partial-view concern already exercised by the real DexYCB
    # session re-runs, not what these tests are meant to isolate.
    obs_pts = pts_world[rng.choice(len(pts_world), 3000, replace=False)]
    return mesh_local, obs_pts, up_hat, R_true, s_true, t_true


class EstimatePoseIsWellFormedAndReproducible(unittest.TestCase):
    """Properties that must hold regardless of the rotation limitation."""

    def test_output_is_well_formed(self):
        mesh_local, obs_pts, up_hat, R_true, s_true, t_true = _synthetic_case(
            seed_axis_matches_truth=True)
        mesh_scaled, pose_y0, diagnostics = estimate_pose(mesh_local, obs_pts, up_hat=up_hat)

        self.assertTrue(diagnostics["registration_ok"], diagnostics)
        self.assertEqual(pose_y0.shape, (7,))
        self.assertTrue(np.isfinite(pose_y0).all())
        self.assertAlmostEqual(np.linalg.norm(pose_y0[:4]), 1.0, places=6)
        self.assertGreater(len(mesh_scaled.vertices), 0)
        self.assertTrue(np.isfinite(mesh_scaled.vertices).all())
        self.assertGreater(diagnostics["final_scale"], 0)

    def test_reproducible_given_same_inputs(self):
        mesh_local, obs_pts, up_hat, _, _, _ = _synthetic_case(seed_axis_matches_truth=True)
        _, pose_a, diag_a = estimate_pose(mesh_local, obs_pts, up_hat=up_hat)
        _, pose_b, diag_b = estimate_pose(mesh_local, obs_pts, up_hat=up_hat)
        np.testing.assert_array_equal(pose_a, pose_b)
        self.assertEqual(diag_a["final_scale"], diag_b["final_scale"])
        self.assertEqual(diag_a["icp_median_residual_m"], diag_b["icp_median_residual_m"])


class RotationRecoveryKnownOpenProblem(unittest.TestCase):
    @unittest.expectedFailure
    def test_rotation_recovery_is_a_known_open_problem(self):
        """The shortest mesh axis is vertical here while the seed aligns the
        longest one, so the rotation is not recovered. An unexpected success
        means this limitation has been removed."""
        mesh_local, obs_pts, up_hat, R_true, s_true, t_true = _synthetic_case(
            seed_axis_matches_truth=False)
        _, pose_y0, diagnostics = estimate_pose(mesh_local, obs_pts, up_hat=up_hat)
        R_est = Rotation.from_quat(pose_y0[:4]).as_matrix()
        angle_deg = _rotation_angle_deg(R_true, R_est)
        self.assertLess(angle_deg, 10.0, f"rotation error {angle_deg:.1f}deg")


class CheckRegistrationDiagnostics(unittest.TestCase):
    def test_accepts_a_clean_fit(self):
        ok, reason = check_registration_diagnostics(dict(icp_median_residual_m=0.005))
        self.assertTrue(ok, reason)

    def test_rejects_missing_or_nonfinite_residual(self):
        ok, reason = check_registration_diagnostics(dict(icp_median_residual_m=None))
        self.assertFalse(ok)
        ok, reason = check_registration_diagnostics(dict(icp_median_residual_m=float("inf")))
        self.assertFalse(ok)

    def test_rejects_large_residual(self):
        ok, reason = check_registration_diagnostics(dict(icp_median_residual_m=1e12))
        self.assertFalse(ok)
        self.assertIn("residual", reason)

    def test_rejects_low_absolute_inlier_fraction_even_with_small_residual(self):
        # A low icp_median_residual_m alone isn't sufficient -- this is
        # exactly the gap the old (icp_median_residual_m-only) check had.
        ok, reason = check_registration_diagnostics(
            dict(icp_median_residual_m=0.005, icp_close_fraction_abs=0.1))
        self.assertFalse(ok)

    def test_rejects_final_pose_far_from_coarse_seed(self):
        ok, reason = check_registration_diagnostics(
            dict(icp_median_residual_m=0.005, seed_translation_delta_m=5.0))
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
