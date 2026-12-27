"""Reference hand trajectory: per-frame WiLoR estimates -> DexYCB `pose_m` / `betas`."""
import os

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from handwm_interaction.hand_pose.wilor import predict_frame


def _load_frame(frame_dir, frame_idx):
    import cv2

    path = os.path.join(frame_dir, f"color_{frame_idx:06d}.jpg")
    image_bgr = cv2.imread(path)
    if image_bgr is None:
        raise RuntimeError(f"could not read {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def estimate_hand_trajectory(pipe, folder, frame_indices, intr_color, R_cam2world, t_cam2world,
                             hand_conf=0.3):
    """Run the single-image estimator on every frame and move it to world coordinates.

    Returns (raw_per_frame, valid_mask). Each detected entry holds
    global_orient_world (axis-angle), hand_pose (15,3, parent-relative
    axis-angle), betas (10,) and wrist_world (3,)."""
    R_cam2world = np.asarray(R_cam2world, dtype=np.float64)
    t_cam2world = np.asarray(t_cam2world, dtype=np.float64)
    raw_per_frame = []
    for frame_idx in frame_indices:
        pred = predict_frame(pipe, _load_frame(folder, frame_idx), intr_color, hand_conf=hand_conf)
        if pred is None:
            raw_per_frame.append(None)
            continue
        R_hand_to_cam = Rotation.from_rotvec(pred["global_orient"]).as_matrix()
        global_orient_world = Rotation.from_matrix(R_cam2world @ R_hand_to_cam).as_rotvec()
        cam_t = np.asarray(pred["wrist_camera"], dtype=np.float64)
        wrist_world = R_cam2world @ cam_t + t_cam2world
        raw_per_frame.append({
            "global_orient_world": global_orient_world,
            "hand_pose": pred["hand_pose"],
            "betas": pred["betas"],
            "wrist_world": wrist_world,
        })
    valid_mask = np.array([f is not None for f in raw_per_frame], dtype=bool)
    return raw_per_frame, valid_mask


def aggregate_betas(raw_per_frame, valid_mask):
    """Shared shape: the median of the per-frame estimates over detected frames."""
    if not valid_mask.any():
        raise RuntimeError("no valid frames to aggregate betas from")
    betas_stack = np.stack([f["betas"] for f, ok in zip(raw_per_frame, valid_mask) if ok])
    return np.median(betas_stack, axis=0)


def _fill_gaps_slerp_lerp(values_or_quats, valid_mask, max_gap_frames, kind, name):
    """kind: 'quat' (values_or_quats is (F,4) xyzw, slerp) or 'linear' (any
    (F,D), linear interp). Fills contiguous invalid runs of length
    <= max_gap_frames between two valid neighbors; raises if a run is too
    long, or touches either end (no valid neighbor to interpolate from).
    Returns (filled_values, fill_report: list of {"start","end","length"})."""
    F = len(valid_mask)
    out = values_or_quats.copy()
    fill_report = []
    f = 0
    while f < F:
        if valid_mask[f]:
            f += 1
            continue
        g0 = f
        while f < F and not valid_mask[f]:
            f += 1
        g1 = f  # gap is [g0, g1)
        length = g1 - g0
        if g0 == 0 or g1 == F:
            raise RuntimeError(
                f"{name}: invalid-detection gap [{g0},{g1}) touches a session boundary "
                "-- no valid neighbor on one side to interpolate from")
        if length > max_gap_frames:
            raise RuntimeError(
                f"{name}: invalid-detection gap [{g0},{g1}) has length {length} > "
                f"max_gap_frames={max_gap_frames}")
        lo, hi = g0 - 1, g1
        if kind == "quat":
            slerp = Slerp([0, 1], Rotation.from_quat([out[lo], out[hi]]))
            t = np.linspace(0, 1, length + 2)[1:-1]
            out[g0:g1] = slerp(t).as_quat()
        else:
            t = np.linspace(0, 1, length + 2)[1:-1][:, None]
            out[g0:g1] = out[lo][None, :] * (1 - t) + out[hi][None, :] * t
        fill_report.append({"start": g0, "end": g1, "length": length})
    return out, fill_report


def assemble_pose_m(mano_layer, raw_per_frame, valid_mask, betas_est, max_gap_frames=3):
    """Per-frame estimates -> (pose_m (F,51), fill report) in DexYCB's layout:
    global axis-angle (3), MANO PCA coefficients (45), translation (3).

    The translation is NOT the wrist position: the wrist is at
    rest_wrist(betas) + pose_m[48:51], so the rest-pose wrist of the same betas
    that will drive the hand is subtracted here. Gaps of at most max_gap_frames
    are interpolated; longer or boundary gaps raise."""
    F = len(raw_per_frame)
    wrist_rest = mano_layer.rest_pose(betas_est)["joints"][0, 0]  # (3,), betas_est-dependent

    global_orient_quat = np.zeros((F, 4))  # xyzw, scipy convention
    hand_pose = np.zeros((F, 15, 3))
    wrist_world = np.zeros((F, 3))
    for f, (entry, ok) in enumerate(zip(raw_per_frame, valid_mask)):
        if not ok:
            continue
        global_orient_quat[f] = Rotation.from_rotvec(entry["global_orient_world"]).as_quat()
        hand_pose[f] = entry["hand_pose"]
        wrist_world[f] = entry["wrist_world"]

    global_orient_quat, orient_fill = _fill_gaps_slerp_lerp(
        global_orient_quat, valid_mask, max_gap_frames, "quat", "global_orient")
    hand_pose_flat, pose_fill = _fill_gaps_slerp_lerp(
        hand_pose.reshape(F, 45), valid_mask, max_gap_frames, "linear", "hand_pose")
    wrist_world, wrist_fill = _fill_gaps_slerp_lerp(
        wrist_world, valid_mask, max_gap_frames, "linear", "wrist_world")

    global_orient = Rotation.from_quat(global_orient_quat).as_rotvec()
    # WiLoR returns complete joint rotations while smplx.MANO adds hand_mean
    # internally: subtract the mean exactly once before projecting onto PCA.
    pca_coeffs = (hand_pose_flat - mano_layer.hand_mean) @ np.linalg.inv(mano_layer.hands_components)
    transl = wrist_world - wrist_rest[None, :]

    pose_m_est = np.concatenate([global_orient, pca_coeffs, transl], axis=-1).astype(np.float32)
    fill_report = {
        "n_frames": F, "n_valid_detections": int(valid_mask.sum()),
        "gaps_filled": orient_fill,  # same gaps for all three by construction
    }
    return pose_m_est, fill_report


def reference_trajectory(layer, raw_per_frame, valid_mask):
    """Shared shape plus the longest usable prefix of the clip.

    The first frame must be detected. The clip is cut after the last detection,
    or earlier at the first run of four or more missed frames (too long to
    interpolate). Returns (betas, pose_m, n_frames_kept, fill report)."""
    if not valid_mask[0]:
        raise ValueError("no right hand detected in the initial frame")
    beta = aggregate_betas(raw_per_frame, valid_mask)
    end = int(np.flatnonzero(valid_mask)[-1]) + 1
    for k in range(1, end - 3):
        if not valid_mask[k:k + 4].any():
            end = k
            break
    pose, report = assemble_pose_m(layer, raw_per_frame[:end], valid_mask[:end], beta)
    return beta, pose, end, report
