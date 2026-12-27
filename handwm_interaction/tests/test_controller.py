"""Force-limited tracking and contact telemetry; no dataset assets needed."""
import unittest
import mujoco
import numpy as np
from handwm_interaction.sim.controller import (add_tracking_actuators, contact_observation,
                                               NativeHandTracker)


class Controller(unittest.TestCase):
    def model(self):
        return mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.001"/>
          <worldbody><geom name="floor" type="plane" size="1 1 .1"/>
          <body name="hand_wrist" pos=".3 0 .4"><freejoint name="hand_root"/>
            <geom name="hand_pad" type="sphere" size=".03" mass=".1"/></body>
          <body name="obj" pos="0 0 .03"><freejoint/><geom name="object" type="sphere"
            size=".03" mass=".414"/></body></worldbody></mujoco>''')

    def test_contact_force_world_sign(self):
        m = self.model(); d = mujoco.MjData(m)
        for _ in range(500):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        obs = contact_observation(m, d, m.body("obj").id, np.array([0, 0, 1]))
        self.assertAlmostEqual(obs["support_force_up_n"], .414 * 9.81, delta=.03)

    def test_native_tracker_force_limits_and_object_isolation(self):
        spec = mujoco.MjSpec.from_string('''<mujoco><option timestep=".001"/>
          <worldbody><body name="hand_wrist"><freejoint name="hand_root"/>
            <geom type="sphere" size=".03" mass=".1"/>
            <body pos=".05 0 0"><joint name="hand_finger" type="ball"/>
              <geom type="sphere" size=".01" mass=".01"/></body></body>
            <body pos="1 0 0"><freejoint name="object"/>
              <geom type="sphere" size=".02"/></body></worldbody></mujoco>''')
        add_tracking_actuators(spec, stiffness_scale=10., finger_torque_limit=.3)
        m = spec.compile(); d = mujoco.MjData(m)
        tracker = NativeHandTracker(m, list(range(9)), stiffness_scale=10.)
        ref = d.qpos.copy(); ref[0] += 1.; ref[7:11] = [0., 1., 0., 0.]
        for _ in range(100):
            mujoco.mj_forward(m, d)
            tracker.apply(d, ref, np.zeros(m.nv), extra_force=np.full(m.nv, 1e6) if _ == 0 else None)
            mujoco.mj_forward(m, d)
            np.testing.assert_array_equal(d.qfrc_actuator[9:], 0.)
            np.testing.assert_array_equal(d.qfrc_applied, 0.)
            np.testing.assert_array_equal(d.xfrc_applied, 0.)
            for start, cap in [(0, 50.), (3, 3.), (6, .3)]:
                self.assertLessEqual(np.linalg.norm(d.qfrc_actuator[start:start+3]), cap + 1e-8)
            if _ > 0:
                mujoco.mj_step(m, d)
        self.assertEqual(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number, 0)
