#!/usr/bin/env python
"""Run all stages for one sequence, each in its configured interpreter.

Stages that already succeeded with the same settings are skipped, so an
interrupted run can simply be restarted.
"""
import os
import subprocess
import sys
from pathlib import Path

import _cli

STAGES = ['segment', 'mesh', 'register', 'hand', 'simulate']
SCRIPTS = dict(segment='segment_object.py', mesh='reconstruct_mesh.py', register='register_object.py',
               hand='estimate_hand.py', simulate='simulate.py')


def stage_env(stage, seq):
    """Key of the paths file's `python` table used by a stage."""
    if stage == 'segment':
        return 'sim' if seq.segmentation['source'] == 'dexycb' else 'trellis2'
    return dict(mesh='trellis2', register='sim', hand='wilor', simulate='sim')[stage]


def main():
    p = _cli.parser(__doc__)
    p.add_argument('--stages', nargs='+', choices=STAGES, default=STAGES)
    p.add_argument('--mesh', help='mesh from another generator; the mesh stage is then skipped')
    args = p.parse_args()
    paths, seq, out = _cli.load(args)
    stages = [s for s in STAGES if s in args.stages and not (s == 'mesh' and args.mesh)]
    missing = sorted({stage_env(s, seq) for s in stages} - set(paths.python))
    if missing:
        p.error(f'the paths file has no interpreter for: {", ".join(missing)}')
    env = dict(os.environ, PYTHONNOUSERSITE='1')
    for stage in stages:
        command = [paths.python[stage_env(stage, seq)], str(Path(_cli.ROOT)/'scripts'/SCRIPTS[stage]),
                   '--paths', str(Path(args.paths).resolve()), '--config', str(Path(args.config).resolve()),
                   '--out', str(out)]
        if args.overwrite:
            command.append('--overwrite')
        if stage == 'register' and args.mesh:
            command += ['--mesh', str(Path(args.mesh).resolve())]
        print(f'== {stage}', flush=True)
        code = subprocess.run(command, env=env).returncode
        if code:
            sys.exit(f'stage {stage} failed with exit code {code}')


if __name__ == '__main__':
    main()
