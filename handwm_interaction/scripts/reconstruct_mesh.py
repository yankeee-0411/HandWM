#!/usr/bin/env python
"""Stage 2: textured object mesh from the masked crop with TRELLIS.2."""
import _cli
from handwm_interaction import stages

if __name__ == '__main__':
    args = _cli.parser(__doc__).parse_args()
    paths, seq, out = _cli.load(args)
    stages.mesh(paths, seq, out, overwrite=args.overwrite)
