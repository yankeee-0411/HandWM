"""Hand control references and their time interpolation.

A control A_t is a target wrist pose plus 15 joint rotations. References are
qpos arrays used only as controller targets; MuJoCo interpolates them on the
configuration manifold (no linear blending of PCA or axis-angle vectors).
"""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from handwm_interaction.data.conventions import dexycb_quat_to_mujoco, pca_to_axis_angle, split_pose_m


def compute_frame_targets(pose_m_frames, hands_components, wrist_rest_pos, hand_mean):
    """pose_m (F,51) -> wrist_pos (F,3), wrist_quat (F,4) wxyz and finger_quats
    (F,15,4) wxyz. wrist_pos = rest-pose wrist + pose_m translation."""
    global_orient, pca_coeffs, transl = split_pose_m(pose_m_frames)
    hand_aa = pca_to_axis_angle(pca_coeffs, hands_components) + np.asarray(hand_mean)  # (F,45)
    num_frames = pose_m_frames.shape[0]

    wrist_pos = wrist_rest_pos[None, :] + transl
    wrist_quat = dexycb_quat_to_mujoco(Rotation.from_rotvec(global_orient).as_quat())

    finger_quats = np.zeros((num_frames, 15, 4))
    for j in range(15):
        aa = hand_aa[:, 3 * j:3 * j + 3]
        finger_quats[:, j] = dexycb_quat_to_mujoco(Rotation.from_rotvec(aa).as_quat())
    return wrist_pos, wrist_quat, finger_quats


class HandTrajectory:
    def __init__(self, model, times, positions, smooth=False):
        self.model = model
        self.times = np.asarray(times, dtype=float)
        self.positions = np.asarray(positions, dtype=float)
        self.smooth = smooth
        if (len(self.times) < 2 or self.times[0] != 0 or
                not np.all(np.diff(self.times) > 0) or
                self.positions.shape != (len(self.times), model.nq) or
                not np.isfinite(self.positions).all()):
            raise ValueError('invalid trajectory endpoints or timestamps')
        self.delta = np.zeros((len(self.times)-1, model.nv))
        for i in range(len(self.delta)):
            mujoco.mj_differentiatePos(model, self.delta[i], 1.,
                                     self.positions[i], self.positions[i+1])

    def sample(self, time):
        if time <= 0:
            return self.positions[0].copy(), np.zeros(self.model.nv)
        if time >= self.times[-1]:
            return self.positions[-1].copy(), np.zeros(self.model.nv)
        i = int(np.searchsorted(self.times, time, side='right')-1)
        duration = self.times[i+1]-self.times[i]
        t = (time-self.times[i])/duration
        blend, slope = (3*t*t-2*t**3, 6*t-6*t*t) if self.smooth else (t, 1.)
        q = self.positions[i].copy()
        mujoco.mj_integratePos(self.model, q, self.delta[i], blend)
        return q, self.delta[i]*slope/duration
