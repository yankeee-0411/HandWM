"""Finite table slab fitted to the background depth around the object."""
import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull, Delaunay

from handwm_interaction.data.dexycb import load_intrinsics, load_extrinsics


def depth_support(root, folder, meta, up, object_position, object_bottom, camera,
                  background_mask, frame_index=0):
    """Table height from the background depth of one calibrated RGB-D view.

    folder: the camera directory holding this frame's aligned depth.
    background_mask: (H,W) bool, pixels that may belong to the table.
    Returns (offset along `up`, info incl. the finite table-top polygon).
    Uses background pixels within 40 cm horizontally of the object, a height
    histogram mode and its median."""
    if camera not in meta["serials"]:
        raise ValueError(f"unregistered camera {camera}")
    depth = np.asarray(Image.open(folder / f"aligned_depth_to_color_{frame_index:06d}.png"), dtype=float) / 1000
    background = np.asarray(background_mask, dtype=bool)
    if background.shape != depth.shape:
        raise ValueError("background mask and aligned depth must have the same image shape")
    intr = load_intrinsics(root, camera)["color"]
    yy, xx = np.indices(depth.shape)
    valid = background & (depth > .1) & (depth < 3)
    z = depth[valid]
    local = np.c_[(xx[valid] - intr["ppx"]) * z / intr["fx"],
                  (yy[valid] - intr["ppy"]) * z / intr["fy"], z]
    extr = load_extrinsics(root, meta["extrinsics"])["extrinsics"][camera]
    world = local @ extr[:, :3].T + extr[:, 3]
    height = world @ up
    delta = world - np.asarray(object_position)
    horizontal = np.linalg.norm(delta - (delta @ up)[:, None] * up, axis=1)
    nearby = (horizontal < .4) & (height < object_bottom + .02) & (height > object_bottom - .4)
    heights = height[nearby]
    if len(heights) < 200:
        raise ValueError("insufficient observed background for table support")
    edges = np.arange(heights.min(), heights.max() + .003, .003)
    counts, edges = np.histogram(heights, bins=edges)
    center = (edges[np.argmax(counts)] + edges[np.argmax(counts) + 1]) / 2
    selected = heights[np.abs(heights - center) < .005]
    offset = float(np.median(selected))
    mad = float(np.median(np.abs(selected - offset)))
    if len(selected) < 200 or mad > .003:
        raise ValueError("observed support plane failed coverage/residual checks")
    points = world[nearby][np.abs(heights - offset) < .005]
    axis = np.array([1., 0, 0])
    if abs(axis @ up) > .9:
        axis = np.array([0., 1, 0])
    axis -= (axis @ up) * up
    axis /= np.linalg.norm(axis)
    second = np.cross(up, axis)
    uv = points @ np.stack([axis, second], axis=1)
    hull = ConvexHull(uv)
    polygon = uv[hull.vertices]
    top = polygon[:, :1] * axis + polygon[:, 1:] * second + offset * up
    return offset, dict(source="single-view background depth", source_frame=frame_index,
                        source_camera=camera, samples=len(selected), mad_m=mad,
                        object_bottom_gap_m=float(object_bottom - offset),
                        support_top_vertices=top.tolist())


def support_footprint(top_vertices, up, vertices, table_offset):
    """Where an object's mesh sits relative to the observed finite table."""
    top = np.asarray(top_vertices)
    axis = np.array([1., 0, 0]) if abs(up[0]) < .9 else np.array([0., 1, 0])
    axis -= (axis @ up) * up
    axis /= np.linalg.norm(axis)
    plane = np.stack([axis, np.cross(up, axis)], axis=1)
    hull = Delaunay(top @ plane)
    uv = vertices @ plane
    inside = hull.find_simplex(uv) >= 0
    center = hull.find_simplex(vertices.mean(0, keepdims=True) @ plane)[0] >= 0
    heights = vertices @ up
    return dict(center_over_table=bool(center), vertex_fraction_over_table=float(inside.mean()),
                bottom_gap_m=float(heights.min() - table_offset))
