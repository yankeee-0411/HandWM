"""Simulator-based interaction: reconstructed hand + object -> state trajectory S_1:T.

The initial state is the reconstructed hand pose and object pose at the first
observation; no settling steps are run before t = 0.
"""
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from handwm_interaction.data.dexycb import (camera_pose_mujoco, frame_dir, load_intrinsics, load_meta,
                                            world_up_hat)
from handwm_interaction.hand_pose.mano import FINGER_JOINT_NAMES, ManoLayer
from handwm_interaction.io_utils import load_mask, write_json
from handwm_interaction.object_geometry.registration import validate_object
from handwm_interaction.sim.controller import (WRIST_FORCE_LIMIT, WRIST_TORQUE_LIMIT, NativeHandTracker,
                                               contact_observation)
from handwm_interaction.sim.controls import replan_plan, replay_plan, set_hand_qpos
from handwm_interaction.sim.export import export_trajectories, hand_states_to_mano
from handwm_interaction.sim.hand_model import build_hand_mjcf
from handwm_interaction.sim.object_model import build_object_asset_from_mesh
from handwm_interaction.sim.reference import compute_frame_targets
from handwm_interaction.sim.rollout import rollout, summarise
from handwm_interaction.sim.scene import build_scene, hand_name, object_name, set_object_initial_pose
from handwm_interaction.sim.table import depth_support

def load_hand_input(folder, meta, start_frame, camera=None):
    """(pose_m (F,51) from start_frame, betas (10,), camera serial) of the hand stage."""
    folder = Path(folder)
    info = json.loads((folder/'hand_pose_diagnostics.json').read_text())
    if (info.get('schema_version') != 2 or info.get('mode') not in {'mini', 'monocular'}
            or len(info.get('cameras', [])) != 1 or info.get('hand_side', 'right') != 'right'):
        raise ValueError('hand input must be a single-view right-hand reconstruction')
    source = info['cameras'][0]
    if source not in meta['serials'] or (camera and camera != source):
        raise ValueError(f'hand was estimated from camera {source}, which does not match the sequence')
    start, end = info['frame_range']
    poses = np.load(folder/'pose_m_est.npy')
    beta = np.load(folder/'betas_est.npy')
    if start != start_frame:
        raise ValueError('hand range must start at the sequence start_frame')
    if poses.shape != (end-start, 51) or beta.shape != (10,):
        raise ValueError('hand frame metadata mismatch')
    if not np.isfinite(poses).all() or not np.isfinite(beta).all():
        raise ValueError('nonfinite hand input')
    return poses, beta, source


def simulate(paths, seq, dest, hand_dir, object_dir, background_mask, asset_dir,
             object_mesh=None, object_pose=None, video=None):
    """Run one sequence and write states, trajectories, metrics and video to dest.

    object_dir: registered object directory (mesh_scaled.obj, estimated_pose_y0.npy,
    pose_estimation_diagnostics.json); object_mesh / object_pose override the
    first two, e.g. for a mesh from another generator."""
    cfg = seq.simulation
    video = cfg['video'] if video is None else video
    control = cfg['control']
    if control not in {'replay', 'replan'}:
        raise ValueError(f'unknown control type {control!r}')
    if (cfg['dt'] <= 0 or cfg['friction'] < 0 or cfg['finger_torque'] <= 0 or cfg['tracking_stiffness'] <= 0
            or cfg['lift_hold'] < 0 or cfg['feedforward_ramp'] < 0):
        raise ValueError('invalid simulation settings')
    if control == 'replan':
        if cfg['grasp_frame'] is None:
            raise ValueError('replan needs simulation.grasp_frame, the frame whose grasp configuration is used')
        if cfg['hold_before_lift'] < 1 or cfg['lift_height'] <= 0 or cfg['lift_duration'] <= 0:
            raise ValueError('replan needs hold_before_lift >= 1, a positive lift height and duration')
        if cfg['approach_up'] < 0:
            raise ValueError('approach_up is a non-negative waypoint offset')
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)

    meta = load_meta(paths.data_root, seq.session)
    hand_poses, beta, camera_serial = load_hand_input(hand_dir, meta, seq.start_frame, seq.camera)
    layer = ManoLayer(paths.data_root)
    rest_wrist = layer.rest_pose(beta)['joints'][0, 0]
    grasp_frame = seq.start_frame if cfg['grasp_frame'] is None else cfg['grasp_frame']
    if not 0 <= grasp_frame-seq.start_frame < len(hand_poses):
        raise ValueError(f'grasp frame {grasp_frame} outside the hand trajectory')
    wp, wq, fq = compute_frame_targets(hand_poses[grasp_frame-seq.start_frame:][:1], layer.hands_components,
                                       rest_wrist, layer.hand_mean)
    ycb = meta['ycb_ids'][meta['ycb_grasp_ind']]
    hand_xml = build_hand_mjcf(paths.data_root, meta['mano_calib'][0], beta, out_dir=str(Path(asset_dir)/'hand'))
    up = world_up_hat(paths.data_root, meta['extrinsics'])
    # Two horizontal table axes: `axis` and up x axis.
    axis = np.array([1., 0., 0.]) if abs(up[0]) < .9 else np.array([0., 1., 0.])
    axis -= (axis @ up)*up; axis /= np.linalg.norm(axis)

    # Object: generated mesh, registered initial pose, catalog mass.
    object_dir = Path(object_dir)
    mesh_path = str(object_mesh or object_dir/'mesh_scaled.obj')
    pose_path = object_pose or object_dir/'estimated_pose_y0.npy'
    info = validate_object(object_dir, mesh_path, pose_path)
    if info.get('source_frame', 0) != seq.start_frame:
        raise ValueError('object and hand must be reconstructed at the same initial frame')
    if info.get('source_camera', meta['serials'][0]) != camera_serial:
        raise ValueError('hand and object estimates must use the same calibrated view')
    objpose = np.load(pose_path)
    object_asset = build_object_asset_from_mesh(mesh_path, ycb, seq.session.replace('/', '_')+'_grasp',
                                                str(Path(asset_dir)/'object'))
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    bottom = ((mesh.vertices @ Rotation.from_quat(objpose[:4]).as_matrix().T + objpose[4:]) @ up).min()

    capture_camera = None
    if video:
        cp, cq = camera_pose_mujoco(paths.data_root, meta['extrinsics'], camera_serial)
        intr = load_intrinsics(paths.data_root, camera_serial)['color']
        capture_camera = (cp, cq, float(np.degrees(2*np.arctan(480/(2*intr['fy'])))))

    # Table: finite slab under the convex hull of the background depth around the object.
    frames = frame_dir(paths.data_root, paths.video_root, seq.session, camera_serial, seq.start_frame)
    ground, support_info = depth_support(paths.data_root, frames, meta, up, objpose[4:], bottom, camera_serial,
                                         load_mask(background_mask), frame_index=seq.start_frame)
    top = np.asarray(support_info['support_top_vertices'])
    slab = trimesh.convex.convex_hull(np.r_[top, top-.025*up])
    support_mesh = str((dest/'observed_support.obj').resolve())
    slab.export(support_mesh)

    m, d = build_scene(hand_xml, object_asset, support_mesh, ground, up, timestep=cfg['dt'],
                       sliding_friction=cfg['friction'], tracking_stiffness=cfg['tracking_stiffness'],
                       finger_torque_limit=cfg['finger_torque'], capture_camera=capture_camera)
    set_object_initial_pose(m, d, object_name(), objpose)
    if cfg['contact_timeconst']:
        if cfg['contact_timeconst'] < 2*cfg['dt']:
            raise ValueError('contact time constant below stability limit')
        for i in range(m.ngeom):
            if m.body(int(m.geom_bodyid[i])).name.startswith('hand_'):
                m.geom_solref[i] = [cfg['contact_timeconst'], 1.]
    obj = m.body(object_name()).id

    # Hand DOFs: free wrist (6) followed by the 15 ball joints.
    da = int(m.joint(hand_name('root')).dofadr[0])
    ids = list(range(da, da+6))
    for name in FINGER_JOINT_NAMES[1:]:
        v = int(m.joint(hand_name(name)).dofadr[0])
        ids += list(range(v, v+3))
    set_hand_qpos(m, d.qpos, wp[0], wq[0], fq[0])
    controller = NativeHandTracker(m, ids, cfg['tracking_stiffness'])

    targets = compute_frame_targets(hand_poses, layer.hands_components, rest_wrist, layer.hand_mean)
    if control == 'replay':
        plan = replay_plan(m, d, targets)
    else:
        middle_index = max(0, (grasp_frame-seq.start_frame)//2)
        plan = replan_plan(m, d, obj, ids, targets, middle_index, objpose[4:], up, axis, cfg)
    for name, report in plan.reports.items():
        (dest/f'{name}.json').write_text(json.dumps(report, indent=2)+'\n')

    # Initial state: exact reconstructed hand and object, zero velocity.
    d.qpos[:] = plan.trajectory.positions[0]
    d.qvel[:] = 0.
    mujoco.mj_forward(m, d)
    initial_qpos = d.qpos.copy()
    initial_mano, _ = hand_states_to_mano(m, [initial_qpos], layer.hands_components, layer.hand_mean, rest_wrist)
    np.testing.assert_allclose(initial_mano[0], hand_poses[0], atol=2e-5, rtol=1e-5)
    np.testing.assert_allclose(d.xpos[obj], objpose[4:], atol=1e-12)
    initial_contacts = contact_observation(m, d, obj, up)
    np.save(dest/'hand_initial_pose_m.npy', hand_poses[0])
    np.savez_compressed(dest/'approach_reference.npz', time=plan.trajectory.times,
                        qpos=plan.trajectory.positions, smooth=plan.trajectory.smooth)
    np.save(dest/'object_initial_pose_y.npy', objpose)
    np.save(dest/'hand_source_pose_m.npy', hand_poses)
    wrist = d.qpos[int(m.joint(hand_name('root')).qposadr[0]):][:3]
    write_json(dest/'input_provenance.json', dict(
        session=seq.session, camera=camera_serial, hand_source=str(Path(hand_dir).resolve()),
        object_source=str(object_dir.resolve()), mesh=str(Path(mesh_path).resolve()),
        collision_asset=str(Path(object_asset).resolve()), control=control, start_frame=seq.start_frame,
        grasp_frame=grasp_frame if control == 'replan' else None, output_first_time_s=0.,
        initial_hand_contacts=sum(c['hand'] for c in initial_contacts['contacts']),
        initial_wrist_object_center_distance_m=float(np.linalg.norm(wrist-d.xpos[obj])),
        world_up=up.tolist(), object_mass_kg=float(m.body_mass[obj]), model_dt=cfg['dt'],
        wrist_force_limit_n=WRIST_FORCE_LIMIT, wrist_torque_limit_nm=WRIST_TORQUE_LIMIT,
        finger_torque_limit_nm=cfg['finger_torque'],
        trajectory_units='meters, radians, seconds',
        object_traj_layout='x y z qw qx qy qz',
        object_initial_pose_layout='qx qy qz qw x y z',
        mano_layout='global axis-angle (3), PCA coefficients (45), translation minus rest wrist (3)',
        target_timing='target applied in the immediately preceding physics step; t=0 is initialization'))

    renderer = mujoco.Renderer(m, height=480, width=640) if video else None
    result = rollout(m, d, plan, controller, ids, obj, up, axis, cfg, renderer)
    rows, states = result['rows'], result['states']
    summary = dict(config=dict(cfg, session=seq.session, start_frame=seq.start_frame),
                   initial_hand_contacts=sum(c['hand'] for c in initial_contacts['contacts']),
                   support_info=support_info, **summarise(result, plan, m, obj, up, cfg))
    (dest/'initial_contacts.json').write_text(json.dumps(initial_contacts, indent=2)+'\n')
    with (dest/'contacts.jsonl').open('w') as f:
        for row in rows:
            f.write(json.dumps(row)+'\n')
    np.savez(dest/'states.npz', qpos=states, target=plan.target, up=up, initial_object=result['initial_position'],
             time=np.array([r['time'] for r in rows]))
    export_trajectories(dest, m, [initial_qpos]+states, [initial_qpos]+result['targets'],
                        [0.]+[r['time'] for r in rows], beta, layer, rest_wrist)
    if renderer:
        import imageio.v2 as imageio
        imageio.mimwrite(dest/'render.mp4', result['video_frames'],
                         fps=1/(max(1, round(1/(30*cfg['dt'])))*cfg['dt']))
        np.save(dest/'video_frame_times.npy', result['video_times'])
        renderer.close()
    (dest/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary
