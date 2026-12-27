#!/usr/bin/env python
"""Stage 3: metric scale and initial object pose from masked depth."""
import _cli
from handwm_interaction import stages

if __name__ == '__main__':
    p = _cli.parser(__doc__)
    p.add_argument('--mesh', help='mesh from another generator; default <out>/mesh/mesh.glb')
    args = p.parse_args()
    paths, seq, out = _cli.load(args)
    stages.register(paths, seq, out, overwrite=args.overwrite, mesh_path=args.mesh)
