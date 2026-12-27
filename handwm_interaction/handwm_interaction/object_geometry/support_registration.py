"""EXTENSION, off by default and NOT described in the paper.

Support-aware, multi-hypothesis registration. The paper's registration seeds
rotation by putting the mesh's longest principal axis vertical, which is wrong
for objects lying on their side. This variant searches several seed
orientations and keeps only poses whose mesh bottom rests on the table observed
in the same depth frame.
"""
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from handwm_interaction.object_geometry.registration import (_pca_axes, check_registration_diagnostics,
                                                              refine_similarity_icp)


def silhouette_iou(world, intr, extr, mask):
    cam = (world - extr[:, 3]) @ extr[:, :3]
    cam = cam[cam[:, 2] > .05]
    uv = cam[:, :2] / cam[:, 2:] * [intr['fx'], intr['fy']] + [intr['ppx'], intr['ppy']]
    canvas = Image.new('1', (mask.shape[1], mask.shape[0]))
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in uv[ConvexHull(uv).vertices]], fill=1)
    projected = np.asarray(canvas, dtype=bool)
    return float(np.sum(projected & mask) / max(1, np.sum(projected | mask)))


def drop_sheets(mesh, thickness_ratio=.03, min_width_ratio=.5, overhang=1.3, min_area_fraction=.05):
    """Remove "base plate" sheets: large, thin, square-ish planar components that overhang the rest
    of the shape by >= `overhang` in both in-plane directions (TRELLIS sometimes puts the object on
    such a plate). Flat parts of the object itself (can lids, box faces) do not overhang the rest of
    the object and are kept. Faces of the same plate split off into small fragments (UV seams) are
    removed with it: any face whose centroid lies in the plate's plane band and footprint."""
    merged = mesh.copy()
    merged.merge_vertices()  # position+UV merge: keeps a plate separable from the object it touches
    labels = trimesh.graph.connected_component_labels(merged.face_adjacency, node_count=len(merged.faces))
    area = merged.area_faces
    span = np.ptp(merged.vertices, axis=0).max()
    removed = []
    keep = np.ones(len(mesh.faces), bool)
    for label in np.unique(labels):
        faces = labels == label
        points = merged.vertices[np.unique(merged.faces[faces])]
        if len(points) < 4 or area[faces].sum() < min_area_fraction*area.sum() or faces.all():
            continue
        center = points.mean(0)
        axes = np.linalg.svd(points - center, full_matrices=False)[2]
        extents = np.ptp((points - center) @ axes.T, axis=0)
        if extents[1] < min_width_ratio*extents[0] or extents[2] > thickness_ratio*extents[0]:
            continue
        local = (merged.triangles_center - center) @ axes.T
        half = extents/2*1.05
        band = ((np.abs(local[:, 2]) <= max(2*extents[2], .01*span)) &
                (np.abs(local[:, 0]) <= half[0]) & (np.abs(local[:, 1]) <= half[1]))
        plate = faces | band
        rest = merged.vertices[np.unique(merged.faces[~plate])] if (~plate).any() else None
        if rest is None:
            continue
        rest_extents = np.ptp((rest - center) @ axes[:2].T, axis=0)
        if np.all(extents[:2] >= overhang*rest_extents):
            keep &= ~plate
            removed.append(dict(faces=int(plate.sum()), area_fraction=float(area[plate].sum()/area.sum()),
                                extents=extents.tolist(), rest_in_plane_extents=rest_extents.tolist()))
    if removed and keep.any():
        mesh = mesh.copy()
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
    return mesh, removed


def decompose(T):
    s = float(np.cbrt(max(np.linalg.det(T[:3, :3]), 1e-12)))
    U, _, Vt = np.linalg.svd(T[:3, :3] / s)
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return s, U @ Vt, T[:3, 3].copy()


def search_supported_pose(mesh, obs, mask, intr, extr, up, table, yaw_steps=4, n_samples=12000,
                          n_score_samples=25000, min_silhouette_iou=.45, gap_range=(-.005, .012)):
    """Best pose that passes the registration gates AND rests on the table.

    Seeds: the 6 signed principal axes of the mesh aligned with up, times
    `yaw_steps` yaw angles, each refined by the same trimmed similarity ICP.
    Admissible hypotheses are ranked by depth residual and silhouette overlap
    (not by ICP cost). Returns (mesh_scaled, pose_y0, diagnostics). The mesh is
    stripped of base-plate artifacts and re-centred on its bounding box."""
    mesh, sheets = drop_sheets(mesh)
    recentered = mesh.bounds.mean(0)
    mesh.apply_translation(-recentered)
    icp_samples, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=0)
    score_samples, _ = trimesh.sample.sample_surface(mesh, n_score_samples, seed=31)
    obs_c = obs.mean(0)
    mesh_c, axes, _ = _pca_axes(icp_samples)
    s0 = float(np.linalg.norm(obs - obs_c, axis=1).mean() / np.linalg.norm(icp_samples - mesh_c, axis=1).mean())

    hypotheses = []
    for k, sign in [(k, sign) for k in range(3) for sign in (1., -1.)]:
        align, _ = Rotation.align_vectors([up], [sign*axes[:, k]])
        for yaw in np.arange(yaw_steps) * 2*np.pi/yaw_steps:
            R0 = (Rotation.from_rotvec(yaw*up) * align).as_matrix()
            T0 = np.eye(4); T0[:3, :3] = s0*R0; T0[:3, 3] = obs_c - s0*R0 @ mesh_c
            T, diag = refine_similarity_icp(obs, icp_samples, T0, scale_bounds_factor=3.)
            s, R, t = decompose(T)
            diag.update(final_scale=s, seed_translation_delta_m=float(np.linalg.norm(T[:3, 3]-T0[:3, 3])))
            ok, reason = check_registration_diagnostics(diag)
            vertices = (s*mesh.vertices) @ R.T + t
            gap = float((vertices @ up).min() - table)
            world = (s*score_samples) @ R.T + t
            residual = cKDTree(world).query(obs)[0]
            iou = silhouette_iou(world, intr, extr, mask)
            median, p90 = np.percentile(residual, [50, 90])
            admitted_gap = gap_range[0] <= gap <= gap_range[1]
            admissible = ok and admitted_gap and iou >= min_silhouette_iou
            hypotheses.append(dict(axis=k, sign=sign, yaw_deg=float(np.degrees(yaw)), registration_ok=ok,
                reject_reason=reason if not ok else (None if admissible else
                    ('bottom %.1f mm from table' % (1000*gap) if not admitted_gap else 'low mask silhouette IoU')),
                bottom_gap_m=gap, silhouette_iou=iou, score=float(median + .5*p90 + .01*(1-iou)),
                admissible=admissible, scale=s, quat_xyzw=Rotation.from_matrix(R).as_quat().tolist(),
                translation=t.tolist(), diagnostics=diag))
    admissible = sorted([h for h in hypotheses if h['admissible']], key=lambda h: h['score'])
    if not admissible:
        raise RuntimeError('no hypothesis passes the registration gates while resting on the observed table')
    best = admissible[0]
    pose = np.r_[best['quat_xyzw'], best['translation']]
    diagnostics = dict(best['diagnostics'], registration_ok=True, n_obs_points=int(len(obs)),
        n_mesh_samples=n_samples, shape_recentered_by_local_m=recentered.tolist(), removed_sheets=sheets,
        n_hypotheses=len(hypotheses), n_admissible=len(admissible),
        seed=dict(axis=best['axis'], sign=best['sign'], yaw_deg=best['yaw_deg']),
        bottom_gap_m=best['bottom_gap_m'], silhouette_iou=best['silhouette_iou'], hypothesis_score=best['score'])
    scaled = mesh.copy(); scaled.apply_scale(best['scale'])
    return scaled, pose, diagnostics
