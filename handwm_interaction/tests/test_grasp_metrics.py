import unittest
from handwm_interaction.sim.metrics import grasp_metrics, final_hold_metrics, hand_supported_hold_metrics


class GraspMetrics(unittest.TestCase):
    def test_final_hold_rejects_a_later_drop_or_continuing_slip(self):
        rows = self.rows()
        for i, row in enumerate(rows):
            row.update(time=i*.01, linear_speed_m_s=0., angular_speed_rad_s=0.)
        def score():
            return final_hold_metrics(rows, [0, 0, 0], [0, 0, 1], .01, 4., window=.5)['passed']
        self.assertTrue(score())
        rows[-1]['linear_speed_m_s'] = .03
        self.assertFalse(score())
        rows[-1]['linear_speed_m_s'] = 0.
        rows[-1]['object_pos'] = [0, 0, 0]
        self.assertFalse(score())

    def rows(self, opposed=True, support=0.):
        contacts = [dict(hand=True, body='hand_thumb3', normal_n=3.,
                         normal_world=[1, 0, 0], distance_m=-.001),
                    dict(hand=True, body='hand_index3', normal_n=3.,
                         normal_world=[-1 if opposed else 1, 0, 0], distance_m=-.001)]
        return [dict(phase='motion', object_pos=[0, 0, .06], wrist_pos=[0, 0, .1],
                     wrist_quat=[1, 0, 0, 0], contacts=contacts,
                     support_force_up_n=support) for _ in range(60)]

    def test_sustained_opposed_lift_is_candidate_not_final_acceptance(self):
        result = grasp_metrics(self.rows(), [0, 0, 0], [0, 0, 1], .01, 4.)
        self.assertTrue(result['single_run_grasp_candidate'])
        self.assertEqual(result['acceptance'], 'pending_timestep_and_visual_validation')

    def test_hand_supported_lift_distinguishes_support_from_pinch_and_bounce(self):
        rows = self.rows(opposed=False)
        for i, row in enumerate(rows):
            row.update(time=i*.01, hand_force_up_n=4., linear_speed_m_s=0., angular_speed_rad_s=0.)
        args = (rows, [0, 0, 0], [0, 0, 1], .01, 4.)
        self.assertTrue(hand_supported_hold_metrics(*args, window=.5)['passed'])
        self.assertFalse(final_hold_metrics(*args, window=.5)['passed'])
        rows[-1]['hand_force_up_n'] = 0.
        self.assertFalse(hand_supported_hold_metrics(*args, window=.5)['passed'])

    def test_bounce_same_side_and_table_support_fail(self):
        for rows in [self.rows()[:10], self.rows(opposed=False), self.rows(support=4.)]:
            self.assertFalse(grasp_metrics(rows, [0, 0, 0], [0, 0, 1], .01, 4.)['single_run_grasp_candidate'])

    def test_slipping_and_deep_penetration_fail(self):
        rows = self.rows()
        rows[-1]['wrist_pos'] = [.03, 0, .1]
        self.assertFalse(grasp_metrics(rows, [0, 0, 0], [0, 0, 1], .01, 4.)['single_run_grasp_candidate'])
        rows = self.rows()
        rows[0]['contacts'][0]['distance_m'] = -.01
        self.assertFalse(grasp_metrics(rows, [0, 0, 0], [0, 0, 1], .01, 4.)['single_run_grasp_candidate'])
