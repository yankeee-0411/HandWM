import unittest
import mujoco
import numpy as np
from handwm_interaction.hand_pose.mano import FINGER_JOINT_NAMES
from handwm_interaction.sim.export import hand_states_to_mano
from handwm_interaction.sim.reference import compute_frame_targets


class GraspExport(unittest.TestCase):
    def test_actual_states_round_trip_through_mano_pca_mean_and_wrist_offset(self):
        children = ''.join(f'<body name="hand_{n}"><joint name="hand_{n}" type="ball"/><geom size=".01"/></body>'
                           for n in FINGER_JOINT_NAMES[1:])
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="hand_wrist">'
                    '<freejoint name="hand_root"/><geom size=".01"/>'+children+'</body></worldbody></mujoco>')
        rng = np.random.default_rng(9)
        components = np.eye(45)+rng.normal(0, .02, (45, 45))
        mean, rest = rng.normal(0, .1, 45), np.array([.02, .03, .04])
        source = rng.normal(0, .1, (4, 51))
        wp, wq, fq = compute_frame_targets(source, components, rest, mean)
        states = np.tile(model.qpos0, (4, 1))
        states[:, :3], states[:, 3:7] = wp, wq
        for j, name in enumerate(FINGER_JOINT_NAMES[1:]):
            address = int(model.joint('hand_'+name).qposadr[0])
            states[:, address:address+4] = fq[:, j]
        actual, full = hand_states_to_mano(model, states, components, mean, rest)
        np.testing.assert_allclose(actual, source, atol=1e-10)
        np.testing.assert_allclose(full, source[:, 3:48] @ components + mean, atol=1e-10)
