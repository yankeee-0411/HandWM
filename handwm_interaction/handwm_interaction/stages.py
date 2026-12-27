"""One function per pipeline stage, reading and writing <output>/<stage>/.

Heavy dependencies are imported inside each stage so that a stage only needs
its own environment.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from handwm_interaction.io_utils import load_mask, require_stage, run_stage, write_json


def segmentation_dir(out, frame):
    return Path(out)/'segmentation'/f'frame{frame:06d}'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _camera(seq, meta):
    camera = seq.camera or meta['serials'][0]
    if camera not in meta['serials']:
        raise ValueError(f'unknown calibrated camera {camera}')
    return camera


def segment(paths, seq, out, overwrite=False):
    """Masks of the initial frame (registration, table) and of the mesh frame."""
    from handwm_interaction.data.dexycb import frame_dir, load_meta
    from handwm_interaction.object_geometry.segmentation import Segmenter, segment_frame
    meta = load_meta(paths.data_root, seq.session)
    camera = _camera(seq, meta)
    model = []

    def work(dest, frame):
        if seq.segmentation['source'] == 'predicted' and not model:
            model.append(Segmenter())
        folder = frame_dir(paths.data_root, paths.video_root, seq.session, camera, frame)
        segment_frame(folder, frame, meta, dest, seq.segmentation, model[0] if model else None)

    for frame in sorted({seq.mesh_frame, seq.start_frame}):
        settings = dict(session=seq.session, camera=camera, frame=frame, segmentation=seq.segmentation)
        run_stage(segmentation_dir(out, frame), settings, overwrite, lambda dest: work(dest, frame))


def mesh(paths, seq, out, overwrite=False):
    """TRELLIS.2 mesh from the mesh frame's object crop."""
    require_stage(segmentation_dir(out, seq.mesh_frame), 'segmentation')
    cutout = segmentation_dir(out, seq.mesh_frame)/'cutout.png'

    def work(dest):
        if paths.trellis2_repo:
            sys.path.insert(0, paths.trellis2_repo)
        from handwm_interaction.object_geometry.trellis2 import MODEL, generate_mesh, load_pipeline
        pipeline = load_pipeline()
        generate_mesh(pipeline, cutout, dest/'mesh.glb', seed=seq.mesh['seed'],
                      decimation_target=seq.mesh['decimation_target'])
        write_json(dest/'mesh_generation.json', dict(
            model=MODEL, pipeline_type=pipeline.default_pipeline_type, mesh_seed=seq.mesh['seed'],
            decimation_target=seq.mesh['decimation_target']))

    settings = dict(mesh=seq.mesh, cutout_sha256=_sha(cutout))
    run_stage(Path(out)/'mesh', settings, overwrite, work)


def register(paths, seq, out, overwrite=False, mesh_path=None):
    """Metric scale and initial pose from the initial frame's masked depth.
    mesh_path: a mesh from another generator instead of <out>/mesh/mesh.glb."""
    from handwm_interaction.data.dexycb import (frame_dir, load_extrinsics, load_intrinsics, load_meta,
                                                world_up_hat)
    from handwm_interaction.data.ycb import YCB_NAMES
    from handwm_interaction.object_geometry.registration import (backproject_masked_depth, estimate_pose,
                                                                 load_generated_mesh)
    external = mesh_path is not None
    mask_dir = segmentation_dir(out, seq.start_frame)
    require_stage(mask_dir, 'segmentation')
    if not external:
        require_stage(Path(out)/'mesh', 'mesh')
    mesh_path = Path(mesh_path) if external else Path(out)/'mesh'/'mesh.glb'
    if not mesh_path.is_file():
        raise FileNotFoundError(f'no mesh to register: {mesh_path}')
    meta = load_meta(paths.data_root, seq.session)
    camera = _camera(seq, meta)
    support_aware = seq.registration['support_aware']

    def work(dest):
        folder = frame_dir(paths.data_root, paths.video_root, seq.session, camera, seq.start_frame)
        depth = np.asarray(Image.open(folder/f'aligned_depth_to_color_{seq.start_frame:06d}.png'))
        mask = load_mask(mask_dir/'target_mask.png')
        intr = load_intrinsics(paths.data_root, camera)['color']
        extr = load_extrinsics(paths.data_root, meta['extrinsics'])['extrinsics'][camera]
        points = backproject_masked_depth(depth, mask, intr, extr[:, :3], extr[:, 3])
        up = world_up_hat(paths.data_root, meta['extrinsics'])
        method = 'upright_pca_trimmed_icp'
        if not support_aware:
            scaled, pose, diagnostics = estimate_pose(load_generated_mesh(mesh_path), points, up_hat=up)
        else:
            from scipy.spatial.transform import Rotation
            from handwm_interaction.object_geometry.support_registration import search_supported_pose
            from handwm_interaction.sim.table import depth_support, support_footprint
            if len(points) < 200:
                raise RuntimeError(f'only {len(points)} valid observed points')
            ground, table = depth_support(paths.data_root, folder, meta, up, points.mean(0),
                                          float(np.quantile(points @ up, .01)), camera,
                                          load_mask(mask_dir/'background_mask.png'), frame_index=seq.start_frame)

            def footprint(scaled, pose):
                vertices = Rotation.from_quat(pose[:4]).apply(scaled.vertices)+pose[4:]
                info = support_footprint(table['support_top_vertices'], up, vertices, ground)
                return info, info['center_over_table'] and -.006 <= info['bottom_gap_m'] <= .020

            try:
                scaled, pose, diagnostics = estimate_pose(load_generated_mesh(mesh_path), points, up_hat=up)
                support, supported = footprint(scaled, pose)
            except RuntimeError:
                supported = False
            if not supported:
                method = 'support_aware_multi_hypothesis'
                scaled, pose, diagnostics = search_supported_pose(
                    load_generated_mesh(mesh_path), points, mask, intr, extr, up, ground)
                support, supported = footprint(scaled, pose)
                if not supported:
                    raise RuntimeError(f'registered object unsupported: {support}')
            diagnostics['support_footprint'] = support
        scaled.export(dest/'mesh_scaled.obj')
        np.save(dest/'estimated_pose_y0.npy', pose)
        index = meta['ycb_grasp_ind']
        write_json(dest/'pose_estimation_diagnostics.json', dict(
            diagnostics, registration_method=method, source_frame=seq.start_frame, source_camera=camera,
            object_index=index, ycb_id=meta['ycb_ids'][index], object_name=YCB_NAMES[meta['ycb_ids'][index]],
            mesh_backend='external' if external else 'trellis2', source_mesh=str(mesh_path.resolve()),
            mask_source=str((mask_dir/'target_mask.png').resolve()), n_obs_points_used=len(points)))

    settings = dict(session=seq.session, camera=camera, start_frame=seq.start_frame, support_aware=support_aware,
                    mesh_sha256=_sha(mesh_path), mask_sha256=_sha(mask_dir/'target_mask.png'))
    run_stage(Path(out)/'registration', settings, overwrite, work, inputs=[mesh_path])


def hand(paths, seq, out, overwrite=False):
    """WiLoR reference trajectory and shared shape from the initial frame on."""
    from handwm_interaction.data.dexycb import load_extrinsics, load_intrinsics, load_meta
    meta = load_meta(paths.data_root, seq.session)
    sides = meta.get('mano_sides', ['right'])
    if sides != ['right']:
        raise SystemExit(f'{seq.session}: meta.yml has mano_sides {sides}; this package supports the right hand only')
    camera = _camera(seq, meta)
    folder = Path(paths.video_root)/seq.session/camera
    frames = sorted(int(p.stem.split('_')[-1]) for p in folder.glob('color_*.jpg'))
    frames = [f for f in frames if f >= seq.start_frame]
    if not frames or frames != list(range(seq.start_frame, seq.start_frame+len(frames))):
        raise ValueError(f'{folder} must hold consecutive color_*.jpg frames from start_frame on')

    def work(dest):
        from handwm_interaction.hand_pose.mano import ManoLayer
        from handwm_interaction.hand_pose.trajectory import estimate_hand_trajectory, reference_trajectory
        from handwm_interaction.hand_pose.wilor import load_pipeline
        pipe, layer = load_pipeline(verbose=False), ManoLayer(paths.data_root)
        intr = load_intrinsics(paths.data_root, camera)['color']
        extr = load_extrinsics(paths.data_root, meta['extrinsics'])['extrinsics'][camera]
        raw, valid = estimate_hand_trajectory(pipe, str(folder), frames, intr, extr[:, :3], extr[:, 3])
        beta, pose, end, fill = reference_trajectory(layer, raw, valid)
        np.save(dest/'pose_m_est.npy', pose)
        np.save(dest/'betas_est.npy', beta)
        first = seq.start_frame
        write_json(dest/'hand_pose_diagnostics.json', dict(
            schema_version=2, mode='monocular', cameras=[camera], hand_side='right',
            frame_range=[first, first+end], n_rgb=len(frames), detection_rate=float(valid.mean()),
            detected=(np.flatnonzero(valid)+first).tolist(), missing=(np.flatnonzero(~valid)+first).tolist(),
            gaps_filled=[dict(g, start=g['start']+first, end=g['end']+first) for g in fill['gaps_filled']],
            translation='calibrated 2D reprojection refit'))

    settings = dict(session=seq.session, camera=camera, start_frame=seq.start_frame, n_frames=len(frames))
    run_stage(Path(out)/'hand', settings, overwrite, work)


def simulate(paths, seq, out, overwrite=False, hand_dir=None, object_dir=None, background_mask=None,
             object_mesh=None, object_pose=None, video=None):
    """MuJoCo rollout; see sim/simulate.py. Input overrides allow precomputed results."""
    # Outputs of this run's own stages must be from successful runs; overrides are taken as given.
    if hand_dir is None:
        require_stage(Path(out)/'hand', 'hand')
    if object_dir is None:
        require_stage(Path(out)/'registration', 'registration')
    if background_mask is None:
        require_stage(segmentation_dir(out, seq.start_frame), 'segmentation')
    hand_dir = Path(hand_dir or Path(out)/'hand')
    object_dir = Path(object_dir or Path(out)/'registration')
    background_mask = Path(background_mask or segmentation_dir(out, seq.start_frame)/'background_mask.png')
    inputs = [hand_dir/'pose_m_est.npy', hand_dir/'betas_est.npy', object_mesh or object_dir/'mesh_scaled.obj',
              object_pose or object_dir/'estimated_pose_y0.npy', background_mask]
    for path in inputs:
        if not Path(path).is_file():
            raise FileNotFoundError(f'missing simulation input: {path}')

    def work(dest):
        from handwm_interaction.sim.simulate import simulate as run
        summary = run(paths, seq, dest, hand_dir, object_dir, background_mask, Path(out)/'assets',
                      object_mesh=object_mesh, object_pose=object_pose, video=video)
        print(json.dumps(summary, indent=2), flush=True)

    settings = dict(session=seq.session, camera=seq.camera, start_frame=seq.start_frame, video=video,
                    simulation=seq.simulation, inputs_sha256=[_sha(p) for p in inputs])
    run_stage(Path(out)/'simulation', settings, overwrite, work, inputs=[hand_dir, object_dir, *inputs])
