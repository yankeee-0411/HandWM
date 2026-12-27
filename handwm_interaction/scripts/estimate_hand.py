#!/usr/bin/env python
"""Stage 4: MANO shape and reference trajectory with WiLoR."""
import _cli
from handwm_interaction import stages

if __name__ == '__main__':
    args = _cli.parser(__doc__).parse_args()
    paths, seq, out = _cli.load(args)
    stages.hand(paths, seq, out, overwrite=args.overwrite)
