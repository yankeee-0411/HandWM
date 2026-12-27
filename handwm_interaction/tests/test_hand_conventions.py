"""MANO conventions. Needs the licensed MANO model: set DEXYCB_ROOT to a data
root containing mano_models/MANO_RIGHT.pkl (skipped otherwise)."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = os.environ.get("DEXYCB_ROOT", "")


@unittest.skipUnless(ROOT and (Path(ROOT)/"mano_models"/"MANO_RIGHT.pkl").is_file(),
                     "DEXYCB_ROOT with mano_models/MANO_RIGHT.pkl not set")
class HandConventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import smplx
        from handwm_interaction.hand_pose.mano import ManoLayer
        cls.layer = ManoLayer(ROOT)
        cls.native = smplx.MANOLayer(model_path=ROOT + "/mano_models/MANO_RIGHT.pkl")

    def test_native_to_world_mesh(self):
        import torch
        from handwm_interaction.hand_pose.trajectory import assemble_pose_m
        rng = np.random.default_rng(24)
        for _ in range(3):
            beta = rng.normal(size=10).astype(np.float32)
            aa = rng.normal(scale=0.3, size=(15, 3))
            orient = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
            camera = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
            camera_t = rng.normal(size=3)
            model_t = np.array([0.03, -0.02, 0.8])
            native = self.native(betas=torch.tensor(beta[None]),
                                 global_orient=torch.tensor(orient[None, None], dtype=torch.float32),
                                 hand_pose=torch.tensor(Rotation.from_rotvec(aa).as_matrix()[None], dtype=torch.float32))
            wrist = native.joints.detach().numpy()[0, 0]
            entry = dict(global_orient_world=Rotation.from_matrix(camera @ orient).as_rotvec(),
                         hand_pose=aa, betas=beta,
                         wrist_world=camera @ (wrist + model_t) + camera_t)
            pose, _ = assemble_pose_m(self.layer, [entry], np.array([True]), beta)
            actual = self.layer.forward(pose, beta)["vertices"][0]
            expected = (native.vertices.detach().numpy()[0] + model_t) @ camera.T + camera_t
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)

    def test_mujoco_joint_positions(self):
        import mujoco
        from handwm_interaction.hand_pose.mano import FINGER_JOINT_NAMES
        from handwm_interaction.sim.hand_model import build_hand_mjcf
        from handwm_interaction.sim.reference import compute_frame_targets
        beta = np.linspace(-0.8, 0.8, 10)
        rng = np.random.default_rng(42)
        poses = rng.normal(scale=0.25, size=(4, 51))
        poses[:, 48:] = [0.1, 0.2, 0.8]
        with tempfile.TemporaryDirectory() as tmp:
            model = mujoco.MjModel.from_xml_path(build_hand_mjcf(ROOT, "test", beta, out_dir=tmp))
            data = mujoco.MjData(model)
            wrist_pos, wrist_quat, finger_quats = compute_frame_targets(
                poses, self.layer.hands_components, self.layer.rest_pose(beta)["joints"][0, 0],
                self.layer.hand_mean)
            expected = self.layer.forward(poses, beta)["joints"]
            mocap = model.body("wrist").mocapid[0]
            for frame in range(len(poses)):
                data.mocap_pos[mocap], data.mocap_quat[mocap] = wrist_pos[frame], wrist_quat[frame]
                for j, name in enumerate(FINGER_JOINT_NAMES[1:]):
                    address = model.joint(name).qposadr[0]
                    data.qpos[address:address+4] = finger_quats[frame, j]
                mujoco.mj_forward(model, data)
                actual = np.array([data.xpos[model.body(name).id] for name in FINGER_JOINT_NAMES])
                np.testing.assert_allclose(actual, expected[frame], atol=1e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()
