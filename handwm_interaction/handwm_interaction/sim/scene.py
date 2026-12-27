"""Compose table + hand + object into one MuJoCo model with MjSpec.attach."""

import mujoco
from scipy.spatial.transform import Rotation

from handwm_interaction.data.conventions import dexycb_quat_to_mujoco
from handwm_interaction.sim.controller import add_tracking_actuators

HAND_PREFIX = "hand_"
OBJECT_PREFIX = "obj_"


def hand_name(short):
    return f"{HAND_PREFIX}{short}"


def object_name(short="textured_simple"):
    return f"{OBJECT_PREFIX}{short}"


def build_scene(hand_xml_path, object_xml_path, support_mesh, ground_z, up_hat, *, timestep,
                sliding_friction, tracking_stiffness, finger_torque_limit, capture_camera=None):
    """up_hat: unit vertical of the session's world frame (the frame is a camera
    frame, not gravity aligned). support_mesh: finite table slab (OBJ); a floor
    plane is placed 1 m below it, at ground_z - 1 along up_hat.
    capture_camera: optional (pos, quat_wxyz, fovy_deg) for rendering."""
    spec = mujoco.MjSpec()
    spec.option.timestep = timestep
    spec.option.gravity[:] = -9.81 * up_hat
    # Object collision geoms use condim=6 (torsional and rolling resistance);
    # condim is taken as the maximum over the two geoms of a contact. Elliptic
    # cones and no-slip iterations are the usual companions.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 5
    spec.worldbody.add_light(pos=[0.3, 0.3, 1.0], diffuse=[1, 1, 1])
    spec.worldbody.add_light(pos=[-0.3, -0.3, 1.0], diffuse=[0.4, 0.4, 0.4])

    # A plane geom's normal is local +Z: rotate it onto up_hat.
    plane_rot, _ = Rotation.align_vectors([up_hat], [[0, 0, 1]])
    plane_quat_wxyz = dexycb_quat_to_mujoco(plane_rot.as_quat())
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1],
        pos=(ground_z - 1.) * up_hat,
        quat=plane_quat_wxyz, rgba=[0.6, 0.6, 0.6, 1],
    )
    spec.add_mesh(name="observed_support", file=str(support_mesh))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="observed_support",
                            rgba=[.45, .45, .45, 1])

    if capture_camera is not None:
        pos, quat_wxyz, fovy_deg = capture_camera
        cam = spec.worldbody.add_camera(name="capture_cam", pos=pos, quat=quat_wxyz)
        cam.fovy = fovy_deg

    hand_spec = mujoco.MjSpec.from_file(hand_xml_path)
    wrist = hand_spec.body("wrist")
    wrist.mocap = False
    wrist.add_freejoint(name="root")
    hand_frame = spec.worldbody.add_frame()
    spec.attach(hand_spec, prefix=HAND_PREFIX, frame=hand_frame)

    obj_spec = mujoco.MjSpec.from_file(object_xml_path)
    for g in obj_spec.geoms:
        if g.classname.name == "collision":
            g.condim = 6
    obj_frame = spec.worldbody.add_frame()
    spec.attach(obj_spec, prefix=OBJECT_PREFIX, frame=obj_frame)

    add_tracking_actuators(spec, tracking_stiffness, finger_torque_limit)
    model = spec.compile()
    # Hand geoms take priority, so hand-object contacts use this friction
    # without changing the object's friction against the table.
    for i in range(model.ngeom):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i])) or ""
        if body.startswith(HAND_PREFIX):
            model.geom_priority[i] = 1
            model.geom_condim[i] = 6
            model.geom_friction[i, 0] = sliding_friction
    data = mujoco.MjData(model)
    return model, data


def set_object_initial_pose(model, data, object_body_name, pose_y_0):
    """pose_y_0: (7,) DexYCB scalar-last quaternion + translation."""
    quat_xyzw, transl = pose_y_0[:4], pose_y_0[4:]
    quat_wxyz = dexycb_quat_to_mujoco(quat_xyzw)
    joint_id = model.body(object_body_name).jntadr[0]
    qposadr = model.jnt_qposadr[joint_id]
    data.qpos[qposadr:qposadr + 3] = transl
    data.qpos[qposadr + 3:qposadr + 7] = quat_wxyz
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
