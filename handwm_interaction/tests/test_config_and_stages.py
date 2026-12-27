"""Settings defaults, stage resume logic, dataset-label masks and the replay plan."""
import tempfile
from pathlib import Path
import unittest

import mujoco
import numpy as np
from PIL import Image

from handwm_interaction.config import load_paths, load_sequence
from handwm_interaction import stages
from handwm_interaction.io_utils import load_mask, require_stage, run_stage
from handwm_interaction.object_geometry.segmentation import segment_frame

CONFIGS = Path(__file__).resolve().parents[1]/'configs'


class Settings(unittest.TestCase):
    def test_defaults_are_the_paper_values(self):
        for path in [CONFIGS/'sequence01_can_lift.yaml', CONFIGS/'sequence03_box_lateral.yaml']:
            sim = load_sequence(path).simulation
            self.assertEqual((sim['dt'], sim['friction'], sim['finger_torque']), (1e-4, 1.0, 0.6))
        from handwm_interaction.sim import controller, rollout
        self.assertEqual((controller.WRIST_FORCE_LIMIT, controller.WRIST_TORQUE_LIMIT), (50., 3.))
        self.assertEqual(rollout.RECORD_INTERVAL, .005)

    def test_replan_needs_a_grasp_frame_at_or_after_the_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            sequence = Path(tmp)/'s.yaml'
            for text in ['session: a/b\n',
                         'session: a/b\nstart_frame: 8\nsimulation: {grasp_frame: 7}\n',
                         'session: a/b\nsimulation: {control: nudge}\n']:
                sequence.write_text(text)
                with self.assertRaises(ValueError):
                    load_sequence(sequence)
            sequence.write_text('session: a/b\nstart_frame: 8\nsimulation: {grasp_frame: 8}\n')
            self.assertEqual(load_sequence(sequence).simulation['grasp_frame'], 8)

    def test_unknown_keys_are_rejected_and_paths_are_relative_to_their_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            sequence = Path(tmp)/'s.yaml'
            sequence.write_text('session: a/b\nsimulation:\n  lift_heigth: 0.1\n')
            with self.assertRaises(ValueError):
                load_sequence(sequence)
            sequence.write_text('session: a/b\nstart_frame: 8\nsimulation: {control: replay}\n')
            loaded = load_sequence(sequence)
            self.assertEqual((loaded.mesh_frame, loaded.name), (8, 's'))
            paths = Path(tmp)/'paths.yaml'
            paths.write_text('data_root: data\npython: {sim: env/bin/python, wilor: python}\n')
            loaded = load_paths(paths)
            root = Path(tmp).resolve()
            self.assertEqual(loaded.data_root, str(root/'data'))
            self.assertEqual(loaded.video_root, loaded.data_root)
            self.assertEqual(loaded.python, dict(sim=str(root/'env/bin/python'), wilor='python'))


class Stages(unittest.TestCase):
    def test_resume_skips_success_reruns_failure_and_refuses_changed_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fail(folder):
                raise RuntimeError('boom')

            with self.assertRaises(RuntimeError):
                run_stage(tmp, dict(a=1), False, fail)
            run_stage(tmp, dict(a=1), False, calls.append)
            run_stage(tmp, dict(a=1), False, calls.append)
            self.assertEqual(len(calls), 1)
            with self.assertRaises(SystemExit):
                run_stage(tmp, dict(a=2), False, calls.append)
            run_stage(tmp, dict(a=2), True, calls.append)
            self.assertEqual(len(calls), 2)

    def test_redo_leaves_no_stale_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)/'stage'

            def first(folder):
                (folder/'old.txt').write_text('1')
                (folder/'sub').mkdir()
                (folder/'sub'/'deep.txt').write_text('1')

            def fail(folder):
                (folder/'partial.txt').write_text('1')
                raise RuntimeError('boom')

            def names():
                return sorted(p.name for p in stage.iterdir())

            run_stage(stage, dict(a=1), False, first)
            run_stage(stage, dict(a=1), False, fail)          # complete: skipped, nothing touched
            self.assertEqual(names(), ['old.txt', 'status.json', 'sub'])
            with self.assertRaises(RuntimeError):
                run_stage(stage, dict(a=1), True, fail)       # overwrite empties first
            self.assertEqual(names(), ['partial.txt', 'status.json'])
            with self.assertRaises(SystemExit):
                require_stage(stage, 'x')
            run_stage(stage, dict(a=1), False, lambda f: (f/'new.txt').write_text('2'))   # retry
            self.assertEqual(names(), ['new.txt', 'status.json'])
            require_stage(stage, 'x')

    def test_inputs_and_foreign_folders_are_never_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage, outside = Path(tmp)/'stage', Path(tmp)/'outside'
            outside.mkdir()
            (outside/'keep.txt').write_text('1')
            run_stage(stage, dict(a=1), False, lambda f: (f/'mesh.obj').write_text('1'))
            (stage/'link_out').symlink_to(outside/'keep.txt')
            (stage/'dir_link').symlink_to(outside)
            for used in [stage/'mesh.obj', stage, stage/'link_out']:
                with self.assertRaises(SystemExit):
                    run_stage(stage, dict(a=1), True, lambda f: None, inputs=[used])
                self.assertTrue((stage/'mesh.obj').is_file())
                require_stage(stage, 'x')                     # the earlier success is kept
            run_stage(stage, dict(a=1), True, lambda f: None, inputs=[outside/'keep.txt'])
            self.assertEqual([p.name for p in stage.iterdir()], ['status.json'])
            self.assertEqual((outside/'keep.txt').read_text(), '1')   # links are removed, not followed
            foreign = Path(tmp)/'foreign'
            foreign.mkdir()
            (foreign/'data.txt').write_text('1')
            with self.assertRaises(SystemExit):
                run_stage(foreign, dict(a=1), True, lambda f: None)
            self.assertEqual((foreign/'data.txt').read_text(), '1')

    def test_stages_require_successful_upstream_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            seq = load_sequence(CONFIGS/'sequence01_can_lift.yaml')

            def fail(folder):
                (folder/'cutout.png').write_text('stale')
                raise RuntimeError('boom')

            with self.assertRaises(RuntimeError):
                run_stage(stages.segmentation_dir(out, seq.mesh_frame), {}, False, fail)
            for call in [lambda: stages.mesh(None, seq, out), lambda: stages.register(None, seq, out),
                         lambda: stages.simulate(None, seq, out)]:
                with self.assertRaisesRegex(SystemExit, 'has not completed successfully'):
                    call()

    def test_dataset_label_masks_and_cutout(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames, dest = Path(tmp)/'serial', Path(tmp)/'out'
            frames.mkdir(); dest.mkdir()
            seg = np.zeros((60, 80), np.uint8)
            seg[25:35, 30:50] = 1      # grasped object
            seg[5:10, 5:10] = 4        # another object
            seg[40:50, 60:70] = 255    # hand
            Image.fromarray(np.full((60, 80, 3), 128, np.uint8)).save(frames/'color_000003.jpg')
            np.savez(frames/'labels_000003.npz', seg=seg)
            meta = dict(ycb_ids=[4, 1], ycb_grasp_ind=1)
            segment_frame(frames, 3, meta, dest, dict(source='dexycb'))
            np.testing.assert_array_equal(load_mask(dest/'target_mask.png'), seg == 1)
            np.testing.assert_array_equal(load_mask(dest/'background_mask.png'), seg == 0)
            cutout = Image.open(dest/'cutout.png')
            self.assertEqual((cutout.mode, cutout.size), ('RGBA', (60, 50)))


class Replay(unittest.TestCase):
    def test_replay_follows_the_reference_at_capture_rate_without_moving_the_object(self):
        from handwm_interaction.hand_pose.mano import FINGER_JOINT_NAMES
        from handwm_interaction.sim.controls import replay_plan
        fingers = ''.join(f'<body name="hand_{n}"><joint name="hand_{n}" type="ball"/><geom size=".01"/></body>'
                          for n in FINGER_JOINT_NAMES[1:])
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="hand_wrist"><freejoint name="hand_root"/><geom size=".01"/>'
            + fingers + '</body><body name="obj" pos="1 0 0"><freejoint/><geom size=".02"/></body>'
            '</worldbody></mujoco>')
        data = mujoco.MjData(model)
        frames = 4
        wrist_pos = np.c_[np.arange(frames)*.01, np.zeros((frames, 2))]
        quats = np.tile([1., 0, 0, 0], (frames, 15, 1))
        plan = replay_plan(model, data, (wrist_pos, quats[:, 0], quats))
        self.assertAlmostEqual(plan.close_duration, 3/30)
        q, v = plan.trajectory.sample(1.5/30)
        self.assertAlmostEqual(q[0], .015)
        self.assertAlmostEqual(v[0], .3)
        np.testing.assert_array_equal(q[-7:], model.qpos0[-7:])


if __name__ == '__main__':
    unittest.main()
