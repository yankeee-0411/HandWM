"""The two kinds of hand controls A_1:T.

`replay`  : the reconstructed reference trajectory at the capture rate.
`replan`  : approach - closure - lift, built from one grasp configuration of the
            reference that is first made contact-consistent.
Both start at the exact reconstructed initial hand pose and only ever change
controller targets; the object state is never written.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from handwm_interaction.data.dexycb import CAPTURE_FPS
from handwm_interaction.hand_pose.mano import FINGER_JOINT_NAMES
from handwm_interaction.sim.contact_fit import allocate_static_grasp, fit_contact_pose
from handwm_interaction.sim.reference import HandTrajectory
from handwm_interaction.sim.scene import hand_name


@dataclass
class Plan:
    trajectory: HandTrajectory       # timed controller references
    target: np.ndarray               # final grasp / last reference qpos
    close_duration: float            # duration of closure (replay: of the clip)
    approach_duration: float
    feedforward: np.ndarray = None   # hand-only generalized force (nv,), or None
    reports: dict = field(default_factory=dict)   # name -> JSON-serialisable planning record


def set_hand_qpos(model, qpos, wrist_pos, wrist_quat, finger_quats):
    """Write one hand configuration (wrist + 15 joints) into a qpos array."""
    qa = int(model.joint(hand_name('root')).qposadr[0])
    qpos[..., qa:qa+3], qpos[..., qa+3:qa+7] = wrist_pos, wrist_quat
    for j, name in enumerate(FINGER_JOINT_NAMES[1:]):
        address = int(model.joint(hand_name(name)).qposadr[0])
        qpos[..., address:address+4] = finger_quats[..., j, :]


def reference_qpos(model, base_qpos, targets):
    """(F, nq) reference for per-frame targets (wrist_pos, wrist_quat, finger_quats)."""
    source_qpos = np.repeat(base_qpos[None], len(targets[0]), axis=0)
    set_hand_qpos(model, source_qpos, *targets)
    return source_qpos


def replay_plan(model, data, targets):
    """data.qpos holds the grasp-frame configuration; targets cover all frames."""
    target = data.qpos.copy()
    mujoco.mj_forward(model, data)
    source_qpos = reference_qpos(model, target, targets)
    n = len(source_qpos)
    return Plan(HandTrajectory(model, np.arange(n)/CAPTURE_FPS, source_qpos),
                source_qpos[-1].copy(), (n-1)/CAPTURE_FPS, 0.)


def replan_plan(model, data, object_body, hand_dofs, targets, middle_index, object_position,
                up, axis, cfg):
    """data.qpos holds the grasp-frame configuration and the initial object pose.

    1. contact-consistent fit of the grasp; 2. optional static feedforward LP;
    3. a second fit with fingertip clearance for the pregrasp; 4. a waypoint path
    initial pose -> intermediate -> pregrasp -> grasp, smoothly interpolated."""
    if cfg['pregrasp_clearance'] <= 0 or cfg['approach_duration'] <= 0 or cfg['close_duration'] <= 0:
        raise ValueError('replanning needs a positive pregrasp clearance and positive durations')
    reports = {}
    fitted, planned_contacts, reports['pose_fit'] = fit_contact_pose(
        model, data, object_body, hand_dofs,
        translation_limit=cfg['fit_translation_limit'], rotation_limit_deg=cfg['fit_rotation_limit_deg'],
        search_distance=cfg['fit_search_distance'])
    data.qpos[:] = fitted
    target = data.qpos.copy()
    mujoco.mj_forward(model, data)

    feedforward = None
    allocation = allocate_static_grasp(model, data, object_body, hand_dofs, planned_contacts,
                                       cfg['friction'], cfg['finger_torque'])
    reports['allocation'] = allocation
    if not allocation['feasible'] and cfg['feedforward']:
        raise ValueError('static force allocation infeasible: '+allocation['reason'])
    if allocation['feasible'] and cfg['feedforward']:
        feedforward = np.asarray(allocation['generalized_force'])

    # The pregrasp fit starts from the fitted grasp and uses the default bounds.
    open_pose, _, reports['pregrasp_fit'] = fit_contact_pose(model, data, object_body, hand_dofs,
                                                             pad_distance=cfg['pregrasp_clearance'])
    data.qpos[:] = open_pose
    mujoco.mj_forward(model, data)

    source_qpos = reference_qpos(model, target, targets)
    qa = int(model.joint(hand_name('root')).qposadr[0])
    middle = source_qpos[middle_index].copy()
    if cfg['approach_style'] == 'standoff':
        # Open grasp shape, offset horizontally towards the initial wrist side.
        if cfg['standoff'] <= 0:
            raise ValueError('standoff must be positive')
        direction = source_qpos[0, qa:qa+3]-object_position
        direction -= (direction@up)*up
        direction /= max(np.linalg.norm(direction), 1e-12)
        if np.linalg.norm(direction) < .9:
            raise ValueError('cannot define horizontal approach from initial wrist')
        middle = open_pose.copy()
        middle[qa:qa+3] += cfg['standoff']*direction
    elif cfg['approach_style'] != 'source':
        raise ValueError(f"unknown approach style {cfg['approach_style']!r}")
    middle[qa:qa+3] += cfg['approach_lateral']*axis
    middle[qa:qa+3] += cfg['approach_up']*up
    approach, close = cfg['approach_duration'], cfg['close_duration']
    trajectory = HandTrajectory(model, [0., .5*approach, approach, approach+close],
                                [source_qpos[0], middle, open_pose, target], smooth=True)
    return Plan(trajectory, target, close, approach, feedforward, reports)
