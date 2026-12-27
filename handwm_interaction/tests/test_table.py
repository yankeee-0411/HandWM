"""Table height from a synthetic depth frame of a level plane."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from handwm_interaction.sim.table import depth_support


class DepthSupport(unittest.TestCase):
    def test_plane_offset_and_polygon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'calibration'/'intrinsics').mkdir(parents=True)
            (root/'calibration'/'extrinsics_c').mkdir()
            (root/'calibration'/'intrinsics'/'cam_640x480.yml').write_text(
                'color: {fx: 600.0, fy: 600.0, ppx: 40.0, ppy: 30.0}\n')
            identity = '[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]'
            (root/'calibration'/'extrinsics_c'/'extrinsics.yml').write_text(
                f'master: cam\nextrinsics: {{cam: {identity}}}\n')
            Image.fromarray(np.full((60, 80), 800, np.uint16)).save(root/'aligned_depth_to_color_000000.png')
            up = np.array([0., 0, -1])       # camera looks straight down at the table
            offset, info = depth_support(str(root), root, dict(serials=['cam'], extrinsics='c'), up,
                                         object_position=[0, 0, .75], object_bottom=-.8, camera='cam',
                                         background_mask=np.ones((60, 80), bool))
            self.assertAlmostEqual(offset, -.8)
            self.assertEqual(info['source_camera'], 'cam')
            np.testing.assert_allclose(np.asarray(info['support_top_vertices']) @ up, -.8)


if __name__ == '__main__':
    unittest.main()
