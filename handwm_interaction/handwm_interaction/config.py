"""Two YAML files drive the pipeline: machine paths and per-sequence settings.

Of the defaults below, the paper states simulation.dt (0.1 ms), friction (1)
and finger_torque (0.6 N m). It also states the 5 ms record interval and the
wrist force / torque bounds (50 N, 3 N m), which are constants in
sim/rollout.py and sim/controller.py. All other defaults are not stated in the
paper; they are the experiment runner's settings. A sequence file only needs to
list what differs.
"""
import copy
import os
from pathlib import Path
from types import SimpleNamespace

import yaml

SEQUENCE_DEFAULTS = dict(
    name=None,                 # output folder name; default: the sequence file's stem
    session=None,              # <subject>/<sequence> below data_root
    camera=None,               # calibrated camera serial; default meta.yml serials[0]
    start_frame=0,             # original frame index of the initial observation I0
    mesh_frame=None,           # frame whose object crop is given to TRELLIS.2; default start_frame
    segmentation=dict(
        source='predicted',    # predicted (Grounding DINO + SAM 2) | dexycb (dataset labels)
        target_prompt=None,    # replaces the built-in detector prompt of the target
        target_rank=1),        # take the n-th usable detection of the target
    mesh=dict(
        seed=1,
        decimation_target=100_000),   # face budget of the exported TRELLIS.2 mesh
    registration=dict(
        support_aware=False),         # extension, not described in the paper
    simulation=dict(
        control='replan',             # replay | replan
        # integration and contact
        dt=0.0001,                    # s
        friction=1.0,
        finger_torque=0.6,            # N m, bound per finger joint
        tracking_stiffness=1.0,       # scales the PD gains
        contact_timeconst=0.004,      # s, solref time constant of the hand geoms
        # replan only: grasp fit
        grasp_frame=None,             # original frame index of the grasp configuration
        fit_translation_limit=0.05,   # m
        fit_rotation_limit_deg=45.0,
        fit_search_distance=0.08,     # m
        pregrasp_clearance=0.005,     # m, fingertip distance of the pregrasp
        feedforward=True,             # static-support LP torques
        # replan only: waypoint path
        approach_style='source',      # source | standoff
        standoff=0.10,                # m
        approach_lateral=0.0,         # m, waypoint offset along the first table axis
        approach_up=0.0,              # m, waypoint offset upwards
        approach_duration=1.5,        # s
        close_duration=1.0,           # s
        # hold and lift (s, m); lift_hold is also the final hold of replay
        hold_before_lift=2.0,
        feedforward_ramp=0.3,
        lift_height=0.10,
        lift_lateral=[0.0, 0.0],      # motion along the two table axes during the lift
        lift_duration=1.2,
        lift_hold=2.0,
        video=True))


def _merge(defaults, values, where):
    unknown = set(values) - set(defaults)
    if unknown:
        raise ValueError(f'unknown key(s) in {where}: {sorted(unknown)}')
    merged = copy.deepcopy(defaults)
    for key, value in values.items():
        if isinstance(defaults[key], dict):
            merged[key] = _merge(defaults[key], value or {}, f'{where}.{key}')
        else:
            merged[key] = value
    return merged


def load_sequence(path):
    data = yaml.safe_load(Path(path).read_text()) or {}
    merged = _merge(SEQUENCE_DEFAULTS, data, str(path))
    if not merged['session']:
        raise ValueError(f'{path}: `session` is required')
    merged['name'] = merged['name'] or Path(path).stem
    if merged['mesh_frame'] is None:
        merged['mesh_frame'] = merged['start_frame']
    if merged['segmentation']['source'] not in {'predicted', 'dexycb'}:
        raise ValueError(f'{path}: segmentation.source must be predicted or dexycb')
    control, grasp_frame = merged['simulation']['control'], merged['simulation']['grasp_frame']
    if control not in {'replay', 'replan'}:
        raise ValueError(f'{path}: simulation.control must be replay or replan')
    if control == 'replan' and (grasp_frame is None or grasp_frame < merged['start_frame']):
        raise ValueError(f'{path}: replan needs simulation.grasp_frame, an original frame index not before '
                         f'start_frame (got {grasp_frame})')
    return SimpleNamespace(**merged)


def load_paths(path):
    """Relative entries are resolved against the directory of the paths file."""
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text()) or {}
    keys = {'data_root', 'video_root', 'output_root', 'python', 'trellis2_repo', 'hf_home'}
    if set(data) - keys:
        raise ValueError(f'unknown key(s) in {path}: {sorted(set(data) - keys)}')
    if not data.get('data_root'):
        raise ValueError(f'{path}: `data_root` is required')

    def resolve(value):
        if value is None:
            return None
        # abspath, not resolve(): a virtualenv interpreter is a symlink that must be kept.
        return os.path.abspath(os.path.join(path.parent, os.path.expanduser(str(value))))

    python = {name: (resolve(value) if os.sep in str(value) else value)
              for name, value in (data.get('python') or {}).items()}
    paths = SimpleNamespace(
        data_root=resolve(data['data_root']),
        video_root=resolve(data.get('video_root') or data['data_root']),
        output_root=resolve(data.get('output_root') or '../outputs'),
        python=python,
        trellis2_repo=resolve(data.get('trellis2_repo')),
        hf_home=resolve(data.get('hf_home')))
    if paths.hf_home:
        os.environ.setdefault('HF_HOME', paths.hf_home)
    return paths
