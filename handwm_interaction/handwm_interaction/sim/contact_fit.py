"""Contact-consistent grasp fitting and optional static force feedforward."""
import mujoco
import numpy as np
from scipy.optimize import linprog

from handwm_interaction.sim.controller import FINGER_TORQUE_LIMIT, WRIST_FORCE_LIMIT, WRIST_TORQUE_LIMIT


def fit_contact_pose(model, data, object_body, hand_dofs, iterations=100, pad_distance=-.00005,
                     translation_limit=.03, rotation_limit_deg=30., search_distance=.025):
    """Bounded projected least squares that makes a hand pose contact-consistent.

    Optimises all hand DOFs (wrist translation and rotation, every finger ball
    joint), each translation / joint rotation clipped to its bound relative to
    the input pose. Distal-segment geoms within `search_distance` are drawn to
    `pad_distance` from the object surface (negative = inside, positive =
    fingertip clearance); other hand geoms are only pushed out to 0.2 mm
    clearance. Only a ghost state changes: the object stays at its initial pose.

    Returns (qpos, planned fingertip contacts, diagnostics)."""
    ids = np.asarray(hand_dofs)
    ghost = mujoco.MjData(model)
    original = data.qpos.copy(); candidate = original.copy()
    objects = [i for i in range(model.ngeom) if model.geom_bodyid[i] == object_body and model.geom_contype[i]]
    hand = [i for i in range(model.ngeom) if model.geom_contype[i] and
            model.body(int(model.geom_bodyid[i])).name.startswith('hand_')]
    if translation_limit <= 0 or rotation_limit_deg <= 0 or search_distance <= 0:
        raise ValueError('grasp fitting bounds must be positive')

    def nearest(geom, surfaces, cutoff):
        closest, best_segment = cutoff, np.zeros(6)
        for surface in surfaces:
            segment = np.zeros(6)
            distance = mujoco.mj_geomDistance(model, ghost, geom, surface, cutoff, segment)
            if distance < closest:
                closest, best_segment = distance, segment
        return closest, best_segment

    scales = np.r_[np.full(3, translation_limit), np.full(len(ids)-3, np.deg2rad(rotation_limit_deg))]
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    total = np.zeros(model.nv)
    bounded = np.zeros(len(ids))
    for iteration in range(iterations):
        ghost.qpos[:] = candidate; mujoco.mj_forward(model, ghost)
        rows, rhs = [], []
        for geom in hand:
            name = model.body(int(model.geom_bodyid[geom])).name
            leaf = name.endswith('3')
            desired, weight = pad_distance if leaf else .0002, 1. if leaf else 2.
            distance, segment = nearest(geom, objects, search_distance)
            # Coincident closest points have no usable direction.
            if distance >= search_distance or (not leaf and distance >= desired) or abs(distance) < 1e-9:
                continue
            point = segment[:3]
            normal = (segment[3:]-segment[:3])/distance
            mujoco.mj_jac(model, ghost, jp, jr, point, int(model.geom_bodyid[geom]))
            rows.append(weight * (-normal @ jp[:, ids]) * scales)
            rhs.append(weight * (desired-distance))
        mujoco.mj_differentiatePos(model, total, 1., original, candidate)
        if not rows:
            break
        matrix = np.vstack([rows, .0005*np.eye(len(ids))])
        residual = np.r_[rhs, -.0005*total[ids]/scales]
        increment = np.linalg.lstsq(matrix, residual, rcond=None)[0]*scales
        for j in range(0, len(ids), 3):
            limit = .001 if j == 0 else .03
            increment[j:j+3] /= max(1., np.linalg.norm(increment[j:j+3])/limit)
        full = np.zeros(model.nv); full[ids] = increment
        mujoco.mj_integratePos(model, candidate, full, 1.)
        mujoco.mj_differentiatePos(model, total, 1., original, candidate)
        full[:] = 0.; bounded = total[ids].copy()
        for j in range(0, len(ids), 3):
            bounded[j:j+3] /= max(1., np.linalg.norm(bounded[j:j+3])/scales[j])
        full[ids] = bounded; candidate = original.copy()
        mujoco.mj_integratePos(model, candidate, full, 1.)
    ghost.qpos[:] = candidate; mujoco.mj_forward(model, ghost)
    contacts = []
    for geom in hand:
        name = model.body(int(model.geom_bodyid[geom])).name
        if not name.endswith('3'):
            continue
        distance, segment = nearest(geom, objects, .025)
        if abs(distance) < .001 and abs(distance) > 1e-9:
            contacts.append(dict(hand=True, body=name, normal_n=1.,
                normal_world=((segment[3:]-segment[:3])/distance).tolist(),
                position=((segment[:3]+segment[3:])/2).tolist(), distance_m=float(distance)))
    diagnostics = dict(translation_m=float(np.linalg.norm(bounded[:3])),
             rotation_max_deg=float(np.degrees(np.linalg.norm(bounded[3:].reshape(-1, 3), axis=1).max())),
             planned_contacts=len(contacts))
    return candidate, contacts, diagnostics


def allocate_static_grasp(model, data, object_body, hand_dofs, contacts, friction=1., finger_torque_limit=FINGER_TORQUE_LIMIT):
    """Linear program for hand-only feedforward torques supporting the object weight.

    Forces at the planned contacts are non-negative combinations of an 8-edge
    pyramid inscribed in the friction cone; the resulting hand generalized
    force, plus gravity compensation, must respect the per-component limits of
    the tracking actuators. Nothing is applied to or written into the object."""
    ids = np.asarray(hand_dofs)
    center = data.xipos[object_body]
    wrench_columns, torque_columns, contact_indices, force_columns = [], [], [], []
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    selected = [c for c in contacts if c['hand'] and c['normal_n'] > .01]
    for ci, c in enumerate(selected):
        normal = np.asarray(c['normal_world']); normal /= np.linalg.norm(normal)
        axis = np.eye(3)[np.argmin(np.abs(normal))]
        tangent = np.cross(normal, axis); tangent /= np.linalg.norm(tangent)
        tangent2 = np.cross(normal, tangent)
        position = np.asarray(c['position'])
        mujoco.mj_jac(model, data, jp, jr, position, model.body(c['body']).id)
        for angle in np.arange(8) * np.pi / 4:
            force = normal + friction * (np.cos(angle)*tangent + np.sin(angle)*tangent2)
            wrench_columns.append(np.r_[force, np.cross(position-center, force)])
            torque_columns.append(jp[:, ids].T @ force)
            force_columns.append(force)
            contact_indices.append(ci)
    if not wrench_columns:
        return dict(feasible=False, reason='no force-bearing hand contacts')
    wrench = np.array(wrench_columns).T
    torque = np.array(torque_columns).T
    desired = np.r_[-model.body_mass[object_body]*model.opt.gravity, np.zeros(3)]
    caps = np.r_[np.full(3, WRIST_FORCE_LIMIT), np.full(3, WRIST_TORQUE_LIMIT),
                 np.full(len(ids)-6, finger_torque_limit)] / np.sqrt(3)
    bias = data.qfrc_bias[ids]
    solution = linprog(np.ones(wrench.shape[1]), A_ub=np.r_[torque, -torque],
                       b_ub=np.r_[caps-bias, caps+bias], A_eq=wrench, b_eq=desired,
                       bounds=(0, None), method='highs')
    if not solution.success:
        unconstrained = linprog(np.ones(wrench.shape[1]), A_eq=wrench, b_eq=desired,
                                bounds=(0, None), method='highs')
        diagnostic = dict(feasible=False, reason=solution.message,
                          contacts=selected,
                          force_only_wrench_feasible_without_actuator_limits=bool(unconstrained.success))
        if unconstrained.success:
            required = torque @ unconstrained.x + bias
            diagnostic.update(unbounded_hand_force=required.tolist(),
                unbounded_max_finger_torque_nm=float(np.linalg.norm(required[6:].reshape(-1, 3), axis=1).max()))
        return diagnostic
    generalized = np.zeros(model.nv); generalized[ids] = torque @ solution.x
    forces = np.zeros((len(selected), 3))
    for ci, force, amount in zip(contact_indices, force_columns, solution.x):
        forces[ci] += force * amount
    return dict(feasible=True, generalized_force=generalized.tolist(),
                contact_forces=forces.tolist(), contacts=selected,
                achieved_wrench=(wrench @ solution.x).tolist(), desired_wrench=desired.tolist(),
                total_normal_n=float(solution.fun),
                maximum_finger_torque_nm=float(np.linalg.norm(
                    (generalized[ids]+bias)[6:].reshape(-1, 3), axis=1).max()))
