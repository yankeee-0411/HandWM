import unittest
import mujoco
import numpy as np
from handwm_interaction.sim.reference import HandTrajectory


class HandTrajectoryTests(unittest.TestCase):
    def test_exact_start_and_waypoints_with_untouched_object(self):
        m = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body><freejoint/><geom type="sphere" size=".01"/></body>
          <body pos="0 0 1"><freejoint/><geom type="sphere" size=".01"/></body>
        </worldbody></mujoco>''')
        start = m.qpos0.copy()
        middle = start.copy(); middle[0] = .2
        end = start.copy(); end[1] = .3; end[3:7] = [0., 1., 0., 0.]
        path = HandTrajectory(m, [0, 1, 2], [start, middle, end], smooth=True)
        for t, expected in [(0, start), (1, middle), (2, end), (3, end)]:
            q, v = path.sample(t)
            np.testing.assert_allclose(q, expected, atol=1e-12)
            np.testing.assert_allclose(v, 0, atol=1e-12)
        for t in np.linspace(0, 2, 51):
            q, v = path.sample(t)
            np.testing.assert_array_equal(q[7:], start[7:])
            np.testing.assert_array_equal(v[6:], np.zeros(6))
            self.assertAlmostEqual(np.linalg.norm(q[3:7]), 1.)

    def test_replay_preserves_capture_timing(self):
        m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size=".01"/></body></worldbody></mujoco>')
        q = m.qpos0.copy(); end = q.copy(); end[0] = .03
        path = HandTrajectory(m, [0, 1/30], [q, end])
        actual, velocity = path.sample(1/60)
        self.assertAlmostEqual(actual[0], .015)
        self.assertAlmostEqual(velocity[0], .9)


if __name__ == '__main__':
    unittest.main()
