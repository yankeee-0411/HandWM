"""MANO shape beta -> articulated MJCF hand: a free wrist and 15 ball joints.

MANO's (778,16) skinning weight column j covers the mesh region distal to joint
j; column 0 is the palm. The palm and the five distal segments collide through
convex hulls of their assigned vertices, the other phalanges through capsules.
All bodies are built in the flat rest pose with identity local rotations, so a
ball joint's qpos is directly the quaternion of that joint's MANO rotation.
Hand geoms use contype=2 / conaffinity=1: they collide with the object and the
table but not with each other.
"""

import os
import hashlib
import json
import fcntl

import numpy as np
import trimesh

from handwm_interaction.hand_pose.mano import FINGER_JOINT_NAMES, KINEMATIC_PARENTS, ManoLayer


LEAF_JOINTS = {3, 6, 9, 12, 15}


def _children_map(parents):
    children = {j: [] for j in range(len(parents))}
    for j, p in enumerate(parents):
        if p >= 0:
            children[p].append(j)
    return children


def _point_to_segment_dist(points, a, b):
    ab = b - a
    ab_len2 = np.dot(ab, ab)
    if ab_len2 < 1e-12:
        return np.linalg.norm(points - a, axis=-1)
    t = np.clip((points - a) @ ab / ab_len2, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(points - proj, axis=-1)


def _bone_geometry(joints, verts, assign, j, children):
    """Returns (end_point, radius) for the capsule of a NON-LEAF bone j, in
    the same coordinates as `joints`/`verts` (MANO rest frame, i.e. relative
    to joint0 once the caller subtracts it). Leaf bones use a convex hull
    instead -- see _leaf_hull -- and never call this."""
    assert j not in LEAF_JOINTS
    cluster = verts[assign == j]
    end = joints[children[j][0]]
    radius = float(np.percentile(_point_to_segment_dist(cluster, joints[j], end), 75))
    radius = max(radius, 0.004)  # floor so degenerate/sparse clusters don't vanish
    return end, radius


def _leaf_hull(verts, assign, joints, j, out_dir):
    """Builds and exports the convex hull of bone j's assigned vertex
    cluster, in bone j's own body-local frame (origin = joints[j], since
    that's where build_chain places this body's origin -- one more
    subtraction than the palm needs, since the palm's origin is joint0,
    already zeroed by the caller). Returns the mesh filename."""
    cluster = verts[assign == j] - joints[j]
    hull = trimesh.Trimesh(vertices=cluster, faces=[], process=False).convex_hull
    if hull.volume < 1e-9:
        raise RuntimeError(f"leaf hull for bone {j} is degenerate "
                            f"({cluster.shape[0]} pts, volume={hull.volume:.2e})")
    filename = f"{FINGER_JOINT_NAMES[j]}.obj"
    hull.export(os.path.join(out_dir, filename))
    return filename


def _mjcf_body(name, local_pos, joint_xml, geom_xml, children_xml):
    return (
        f'<body name="{name}" pos="{local_pos[0]:.6f} {local_pos[1]:.6f} {local_pos[2]:.6f}">\n'
        f"{joint_xml}{geom_xml}{children_xml}"
        f"</body>\n"
    )


def _build_hand_mjcf_unlocked(root, subject_id, betas, out_dir, overwrite):
    shape_key = hashlib.sha256(np.asarray(betas, dtype="<f4").tobytes()).hexdigest()[:16]
    xml_path = os.path.join(out_dir, "hand.xml")
    palm_obj_path = os.path.join(out_dir, "palm.obj")
    signature = {"geometry_version": "flat_bind_v3_named", "betas_sha256": shape_key}
    signature_path = os.path.join(out_dir, "asset_signature.json")
    if os.path.exists(xml_path) and os.path.exists(signature_path) and not overwrite:
        with open(signature_path) as f:
            if json.load(f) == signature:
                return xml_path

    os.makedirs(out_dir, exist_ok=True)
    layer = ManoLayer(root, flat_hand_mean=True)
    rest = layer.rest_pose(betas)
    verts = rest["vertices"][0]        # (778, 3), MANO rest frame
    joints = rest["joints"][0]         # (16, 3), MANO rest frame
    lbs = layer.lbs_weights()          # (778, 16)
    assign = lbs.argmax(axis=1)        # (778,)
    children = _children_map(KINEMATIC_PARENTS)

    origin = joints[0].copy()
    joints = joints - origin
    verts = verts - origin

    palm_verts = verts[assign == 0]
    palm_hull = trimesh.Trimesh(vertices=palm_verts, faces=[], process=False).convex_hull
    palm_hull.export(palm_obj_path)

    bone_end = {}
    bone_radius = {}
    leaf_mesh_file = {}
    for j in range(1, 16):
        if j in LEAF_JOINTS:
            leaf_mesh_file[j] = _leaf_hull(verts, assign, joints, j, out_dir)
        else:
            end, radius = _bone_geometry(joints, verts, assign, j, children)
            bone_end[j] = end
            bone_radius[j] = radius

    def build_chain(j, parent_pos):
        local_pos = joints[j] - parent_pos
        if j in LEAF_JOINTS:
            geom = (
                f'<geom type="mesh" mesh="{FINGER_JOINT_NAMES[j]}" '
                f'name="{FINGER_JOINT_NAMES[j]}_geom" '
                f'contype="2" conaffinity="1"/>\n'
            )
        else:
            local_end = bone_end[j] - joints[j]
            geom = (
                f'<geom type="capsule" fromto="0 0 0 '
                f"{local_end[0]:.6f} {local_end[1]:.6f} {local_end[2]:.6f}\" "
                f'size="{bone_radius[j]:.6f}" name="{FINGER_JOINT_NAMES[j]}_geom" '
                f'contype="2" conaffinity="1"/>\n'
            )
        joint = f'<joint type="ball" name="{FINGER_JOINT_NAMES[j]}"/>\n'
        child_xml = "".join(build_chain(c, joints[j]) for c in children[j])
        return _mjcf_body(FINGER_JOINT_NAMES[j], local_pos, joint, geom, child_xml)

    finger_roots = children[0]  # [1, 4, 7, 10, 13]
    fingers_xml = "".join(build_chain(j, joints[0]) for j in finger_roots)

    leaf_mesh_assets = "".join(
        f'<mesh name="{FINGER_JOINT_NAMES[j]}" file="{fname}"/>\n    '
        for j, fname in leaf_mesh_file.items()
    )

    xml = f"""<mujoco model="mano_hand_{subject_id}">
  <asset>
    <mesh name="palm" file="palm.obj"/>
    {leaf_mesh_assets}
  </asset>
  <worldbody>
    <body name="wrist" mocap="true">
      <geom type="mesh" mesh="palm" name="palm_geom" rgba="0.85 0.7 0.6 1"
            contype="2" conaffinity="1"/>
      {fingers_xml}
    </body>
  </worldbody>
</mujoco>
"""
    with open(xml_path, "w") as f:
        f.write(xml)
    with open(signature_path, "w") as f:
        json.dump(signature, f, indent=2)
    return xml_path


def build_hand_mjcf(root, subject_id, betas, out_dir, overwrite=False):
    """Write hand.xml (+ hull meshes) for shape `betas` into out_dir/<shape hash>/
    and return its path. Writers of the same cache entry are serialized."""
    shape_key = hashlib.sha256(np.asarray(betas, dtype="<f4").tobytes()).hexdigest()[:16]
    out_dir = os.path.join(out_dir, shape_key)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, ".build.lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _build_hand_mjcf_unlocked(root, subject_id, betas, out_dir, overwrite)
