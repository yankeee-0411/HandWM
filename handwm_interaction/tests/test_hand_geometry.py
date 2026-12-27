import unittest
import numpy as np
from handwm_interaction.hand_pose.geometry import project, fit_translation
from handwm_interaction.hand_pose.wilor import _extract, official_crop_box


class CalibratedGeometry(unittest.TestCase):
    def test_crop_expansion(self):
        # Wide hand: expand width by 256/192; keep center in original pixels.
        box = official_crop_box([10, 20, 106, 84])
        np.testing.assert_allclose(box, [-70, -76, 186, 180])
        # Tall hand: square extent is determined by height.
        np.testing.assert_allclose(official_crop_box([0, 0, 30, 100]), [-85, -50, 115, 150])

    def test_full_intrinsics_translation(self):
        rng = np.random.default_rng(2)
        joints = rng.normal(scale=0.03, size=(21, 3))
        intr = dict(fx=601, fy=587, ppx=301, ppy=219)
        expected = np.array([0.12, -0.03, 0.85])
        found, residual = fit_translation(joints, project(joints+expected, intr), intr, [0, 0, 1])
        np.testing.assert_allclose(found, expected, atol=1e-7)
        self.assertLess(residual, 1e-6)

    def test_translation_rejects_missing_correspondences(self):
        with self.assertRaises(ValueError):
            fit_translation(np.zeros((5, 3)), np.zeros((5, 2)),
                            dict(fx=600, fy=600, ppx=320, ppy=240), [0, 0, 1])

    def test_model_translation_is_not_the_wrist(self):
        pred = dict(global_orient=np.zeros(3), hand_pose=np.zeros((15, 3)),
                    betas=np.zeros(10), pred_cam_t_full=np.array([0.1, 0.2, 0.7]),
                    pred_keypoints_3d=np.tile([0.095, 0.006, 0.006], (21, 1)))
        out = _extract(pred)
        np.testing.assert_allclose(out["wrist_camera"], [0.195, 0.206, 0.706])


if __name__ == "__main__":
    unittest.main()
