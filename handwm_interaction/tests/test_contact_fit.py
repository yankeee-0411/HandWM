"""Contact-consistent fit and static feedforward LP on small synthetic models."""
import unittest
import mujoco
import numpy as np
from handwm_interaction.sim.contact_fit import allocate_static_grasp, fit_contact_pose


class ContactFit(unittest.TestCase):
    def test_pose_fit_removes_deep_contact_without_moving_object(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="hand_wrist"><freejoint/>
            <geom type="sphere" size=".005" mass=".1" contype="0" conaffinity="0"/>
            <body name="hand_thumb3" pos="-.06 -.01 0"><joint type="ball"/>
              <geom type="sphere" pos=".022 .01 0" size=".01" mass=".01"/></body>
            <body name="hand_index3" pos=".06 .01 0"><joint type="ball"/>
              <geom type="sphere" pos="-.022 -.01 0" size=".01" mass=".01"/></body></body>
          <body name="obj"><freejoint/><geom type="sphere" size=".03" mass=".414"/>
          </body></worldbody></mujoco>''')
        data = mujoco.MjData(model); mujoco.mj_forward(model, data)
        before = data.qpos.copy()
        fitted, contacts, info = fit_contact_pose(model, data, model.body('obj').id, range(12))
        np.testing.assert_array_equal(data.qpos, before)
        np.testing.assert_array_equal(fitted[-7:], before[-7:])
        self.assertEqual(len(contacts), 2)
        self.assertLess(max(abs(c['distance_m']) for c in contacts), .0002)
        self.assertLessEqual(info['translation_m'], .03+1e-9)
        self.assertLessEqual(info['rotation_max_deg'], 30.+1e-9)
        opened, _, _ = fit_contact_pose(model, data, model.body('obj').id,
                                        range(12), pad_distance=.005)
        ghost = mujoco.MjData(model); ghost.qpos[:] = opened
        mujoco.mj_forward(model, ghost)
        for geom in (1, 2):
            distance = mujoco.mj_geomDistance(model, ghost, geom, 3, .02, np.zeros(6))
            self.assertGreater(distance, .004)
        np.testing.assert_array_equal(opened[-7:], before[-7:])
        np.testing.assert_array_equal(data.qpos, before)

    def test_horizontal_pinch_needs_friction_and_only_commands_hand(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="hand_wrist"><freejoint/>
            <geom type="sphere" size=".005" mass=".1" contype="0" conaffinity="0"/>
            <body name="hand_thumb3" pos="-.04 0 0"><joint type="ball"/>
              <geom type="sphere" size=".01" mass=".01"/></body>
            <body name="hand_index3" pos=".04 0 0"><joint type="ball"/>
              <geom type="sphere" size=".01" mass=".01"/></body></body>
          <body name="obj"><freejoint/><geom type="sphere" size=".03" mass=".414"/>
          </body></worldbody></mujoco>''')
        data = mujoco.MjData(model); mujoco.mj_forward(model, data)
        contacts = [dict(hand=True, body='hand_thumb3', normal_n=1.,
                         normal_world=[1., 0., 0.], position=[-.03, 0., 0.]),
                    dict(hand=True, body='hand_index3', normal_n=1.,
                         normal_world=[-1., 0., 0.], position=[.03, 0., 0.])]
        no_friction = allocate_static_grasp(model, data, model.body('obj').id, range(12), contacts, 0., .3)
        self.assertFalse(no_friction['feasible'])
        result = allocate_static_grasp(model, data, model.body('obj').id, range(12), contacts, 1., .3)
        self.assertTrue(result['feasible'])
        np.testing.assert_allclose(result['achieved_wrench'], [0, 0, .414*9.81, 0, 0, 0], atol=1e-8)
        np.testing.assert_array_equal(result['generalized_force'][12:], 0.)
        np.testing.assert_array_equal(data.qfrc_applied, 0.)
        np.testing.assert_array_equal(data.xfrc_applied, 0.)
        self.assertLessEqual(result['maximum_finger_torque_nm'], .3+1e-9)
