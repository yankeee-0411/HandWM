"""Force-limited, gravity-compensated PD tracking of the hand, and contact telemetry.

Only hand joints get actuators; the object is never actuated or written.
"""
import mujoco
import numpy as np


# Bounds on the NORM of the wrist force, wrist torque and each finger-joint
# torque. They are enforced per component as limit / sqrt(3).
WRIST_FORCE_LIMIT = 50.    # N
WRIST_TORQUE_LIMIT = 3.    # N m
FINGER_TORQUE_LIMIT = .6   # N m


def add_tracking_actuators(spec, stiffness_scale=1., finger_torque_limit=FINGER_TORQUE_LIMIT):
    """Native velocity damping participates in MuJoCo's implicit solver.

    Each Cartesian component is capped at norm_limit/sqrt(3), guaranteeing
    the complete three-axis force/torque is below the specified norm limit.
    Only named hand joints get transmissions; the object is unactuated.
    """
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for joint in spec.joints:
        if not joint.name.startswith('hand_'):
            continue
        free = joint.type == mujoco.mjtJoint.mjJNT_FREE
        if not free and joint.type != mujoco.mjtJoint.mjJNT_BALL:
            raise ValueError('tracking expects free wrist and ball fingers')
        for axis in range(6 if free else 3):
            kd = (100. if axis < 3 else 1.5) if free else .03
            cap = (WRIST_FORCE_LIMIT if axis < 3 else WRIST_TORQUE_LIMIT) if free else finger_torque_limit
            gear = np.zeros(6); gear[axis] = 1.
            actuator = spec.add_actuator(name=f'track_{joint.name}_{axis}',
                                         target=joint.name, gear=gear,
                                         trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                         biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                                         forcelimited=True,
                                         forcerange=[-cap / np.sqrt(3), cap / np.sqrt(3)])
            actuator.gainprm[0] = 1.
            actuator.biasprm[2] = -kd * np.sqrt(stiffness_scale)


class NativeHandTracker:
    """PD forces with native implicit damping and solver-enforced force limits."""
    def __init__(self, model, dofs, stiffness_scale=1.):
        self.model, self.ids = model, np.asarray(dofs)
        self.kp = np.r_[np.full(3, 2500.), np.full(3, 15.),
                        np.full(len(dofs) - 6, .3)] * stiffness_scale
        self.kd = np.r_[np.full(3, 100.), np.full(3, 1.5),
                        np.full(len(dofs) - 6, .03)] * np.sqrt(stiffness_scale)
        self.error = np.zeros(model.nv)
        self.actuators = []
        for dof in dofs:
            jid = model.dof_jntid[dof]
            axis = dof - model.jnt_dofadr[jid]
            self.actuators.append(model.actuator(f'track_{model.joint(jid).name}_{axis}').id)

    def apply(self, data, qref, vref, extra_force=None):
        mujoco.mj_differentiatePos(self.model, self.error, 1., data.qpos, qref)
        # The native actuator adds -kd*qvel and limits the complete force.
        data.ctrl[self.actuators] = (self.kp * self.error[self.ids] +
                                    self.kd * vref[self.ids] + data.qfrc_bias[self.ids])
        if extra_force is not None:
            data.ctrl[self.actuators] += extra_force[self.ids]
        return self.error[self.ids].copy(), data.qfrc_actuator[self.ids].copy()


def contact_observation(model, data, object_body, up):
    """Contacts and net contact forces on the object. support_force collects
    every non-hand contact (the table)."""
    hand_force, support_force = np.zeros(3), np.zeros(3)
    groups, contacts = set(), []
    hand_support = []
    wrench = np.zeros(6)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for i in range(data.ncon):
        c = data.contact[i]
        bodies = [int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])]
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "world" for b in bodies]
        if 0 in bodies and any(n.startswith("hand_") for n in names):
            hand_support.append(dict(bodies=names, distance_m=float(c.dist)))
        if object_body not in bodies or c.efc_address < 0:
            continue
        other = bodies[1] if bodies[0] == object_body else bodies[0]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other) or "world"
        mujoco.mj_contactForce(model, data, i, wrench)
        # The contact frame's first axis points from geom1 to geom2.
        force = c.frame.reshape(3, 3).T @ wrench[:3]
        normal = c.frame.reshape(3, 3)[0].copy()
        if bodies[0] == object_body:
            force *= -1
            normal *= -1
        is_hand = name.startswith("hand_")
        if is_hand:
            hand_force += force
            if wrench[0] > .01:
                groups.add(name.removeprefix("hand_").rstrip("123"))
        else:
            support_force += force
        velocities = []
        for body in bodies:
            mujoco.mj_jac(model, data, jacp, jacr, c.pos, body)
            velocities.append(jacp @ data.qvel)
        local_velocity = c.frame.reshape(3, 3) @ (velocities[1] - velocities[0])
        contacts.append(dict(body=name, hand=is_hand, distance_m=float(c.dist),
                             normal_n=float(wrench[0]), tangent_n=float(np.linalg.norm(wrench[1:3])),
                             slip_m_s=float(np.linalg.norm(local_velocity[1:])),
                             normal_world=normal.tolist(),
                             position=c.pos.copy().tolist(), force_world=force.tolist()))
    return dict(hand_force_world=hand_force.tolist(), hand_force_up_n=float(hand_force @ up),
                support_force_up_n=float(support_force @ up), groups=sorted(groups), contacts=contacts,
                hand_support_contacts=hand_support)
