#!/usr/bin/env python
"""Stage 1: object and background masks (Grounding DINO + SAM 2, or dataset labels)."""
import _cli
from handwm_interaction import stages

if __name__ == '__main__':
    args = _cli.parser(__doc__).parse_args()
    paths, seq, out = _cli.load(args)
    stages.segment(paths, seq, out, overwrite=args.overwrite)
