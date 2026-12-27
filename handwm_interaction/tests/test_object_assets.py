import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch
from handwm_interaction.sim.object_model import build_object_asset_from_mesh


class ObjectAssetCache(TestCase):
    def test_different_or_updated_geometry_does_not_share_a_collision_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/'first.obj', Path(tmp)/'second.obj'
            a.write_text('v 0 0 0\n'); b.write_text('v 1 0 0\n')
            with patch('handwm_interaction.sim.object_model._build_via_obj2mjcf',
                       side_effect=lambda out, *args, **kw: out):
                def build(path):
                    return build_object_asset_from_mesh(str(path), 1, 'same_session', tmp)
                first = build(a)
                self.assertEqual(first, build(a))
                self.assertNotEqual(first, build(b))
                a.write_text('v 0 1 0\n')
                self.assertNotEqual(first, build(a))

    def test_a_build_that_stopped_before_the_mass_fix_is_redone(self):
        with tempfile.TemporaryDirectory() as tmp:
            mesh = Path(tmp)/'mesh.obj'
            mesh.write_text('v 0 0 0\n')
            builds = []

            def convert(command, check):
                out = Path(command[command.index('--obj-dir')+1])/'textured_simple'
                out.mkdir()                      # raises if a partial build was left in place
                (out/'textured_simple.xml').write_text('<mujoco/>')
                builds.append(out)

            def build():
                return build_object_asset_from_mesh(str(mesh), 1, 'session', str(Path(tmp)/'assets'))

            with patch('handwm_interaction.sim.object_model.subprocess.run', side_effect=convert):
                with patch('handwm_interaction.sim.object_model._fix_mass', side_effect=RuntimeError('killed')):
                    with self.assertRaises(RuntimeError):
                        build()
                with patch('handwm_interaction.sim.object_model._fix_mass'):
                    path = build()
                    self.assertEqual(len(builds), 2)
                    self.assertEqual(build(), path)
                    self.assertEqual(len(builds), 2)


if __name__ == '__main__':
    main()
