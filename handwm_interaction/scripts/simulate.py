#!/usr/bin/env python
"""Stage 5: force-limited MuJoCo simulation of the reconstructed hand and object."""
import os
import sys

# Offscreen rendering on a headless Linux machine.
if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

import _cli  # noqa: E402
from handwm_interaction import stages  # noqa: E402

if __name__ == '__main__':
    p = _cli.parser(__doc__)
    p.add_argument('--hand', help='hand stage directory; default <out>/hand')
    p.add_argument('--object', help='registered object directory; default <out>/registration')
    p.add_argument('--object-mesh', help='metric mesh replacing <object>/mesh_scaled.obj')
    p.add_argument('--object-pose', help='(7,) .npy pose replacing <object>/estimated_pose_y0.npy')
    p.add_argument('--background-mask', help='PNG; default the initial frame\'s segmentation output')
    p.add_argument('--no-video', action='store_true')
    args = p.parse_args()
    paths, seq, out = _cli.load(args)
    stages.simulate(paths, seq, out, overwrite=args.overwrite, hand_dir=args.hand, object_dir=args.object,
                    background_mask=args.background_mask, object_mesh=args.object_mesh,
                    object_pose=args.object_pose, video=False if args.no_video else None)
