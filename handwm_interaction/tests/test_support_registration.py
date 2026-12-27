"""Pieces of the (non-paper) support-aware registration extension and the table footprint."""
import unittest
import numpy as np
import trimesh
from handwm_interaction.object_geometry.support_registration import drop_sheets
from handwm_interaction.sim.table import support_footprint


class SupportRegistration(unittest.TestCase):
    def test_overhanging_plate_is_removed_but_box_faces_are_kept(self):
        box = trimesh.creation.box((.3, .2, .4))
        faces = [trimesh.Trimesh(*f) for f in [(box.vertices, box.faces[i:i+2]) for i in range(0, 12, 2)]]
        for face in faces:
            face.remove_unreferenced_vertices()
        loose_box = trimesh.util.concatenate(faces)      # every face its own component (UV seams)
        kept, removed = drop_sheets(loose_box)
        self.assertEqual(removed, [])
        self.assertEqual(len(kept.faces), 12)
        plate = trimesh.creation.box((1., 1., .002))
        plate.apply_translation([0, 0, -.201])
        fragment = trimesh.creation.box((.05, .05, .002))
        fragment.apply_translation([.45, -.45, -.201])
        kept, removed = drop_sheets(trimesh.util.concatenate([loose_box, plate, fragment]))
        self.assertEqual(len(removed), 1)
        np.testing.assert_allclose(kept.extents, [.3, .2, .4], atol=1e-9)

    def test_footprint(self):
        up = np.array([0., 0., 1.])
        top = np.array([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0], [-.5, .5, 0]])
        inside = support_footprint(top, up, np.array([[0, 0, .01], [.1, .1, .1]]), 0.)
        outside = support_footprint(top, up, np.array([[.9, .9, -.004], [1., 1., .1]]), 0.)
        self.assertTrue(inside['center_over_table'])
        self.assertAlmostEqual(inside['bottom_gap_m'], .01)
        self.assertFalse(outside['center_over_table'])
        self.assertAlmostEqual(outside['bottom_gap_m'], -.004)


if __name__ == '__main__':
    unittest.main()
