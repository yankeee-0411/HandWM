"""Export simulated states: object poses, and hand joints converted back to MANO."""
import numpy as np
from scipy.spatial.transform import Rotation

from handwm_interaction.hand_pose.mano import FINGER_JOINT_NAMES
from handwm_interaction.sim.scene import hand_name, object_name


def hand_states_to_mano(model, states, components, mean, wrist_rest):
    states = np.asarray(states)
    root = int(model.joint(hand_name('root')).qposadr[0])
    wrist = states[:, root:root+7]
    global_aa = Rotation.from_quat(wrist[:, [4, 5, 6, 3]]).as_rotvec()
    aa = []
    for name in FINGER_JOINT_NAMES[1:]:
        q = int(model.joint(hand_name(name)).qposadr[0])
        aa.append(Rotation.from_quat(states[:, q+np.array([1, 2, 3, 0])]).as_rotvec())
    full = np.concatenate(aa, axis=1)
    pca = np.linalg.solve(np.asarray(components).T, (full-np.asarray(mean)).T).T
    return np.c_[global_aa, pca, wrist[:, :3]-np.asarray(wrist_rest)], full


def export_trajectories(dest, model, states, targets, times, beta, layer, rest):
    states, targets, times = np.asarray(states), np.asarray(targets), np.asarray(times)
    actual, full = hand_states_to_mano(model, states, layer.hands_components, layer.hand_mean, rest)
    command, _ = hand_states_to_mano(model, targets, layer.hands_components, layer.hand_mean, rest)
    obj = model.body(object_name()).id
    q = int(model.jnt_qposadr[int(model.body_jntadr[obj])])
    np.savez_compressed(dest/'sim_object_trajectory.npz', time=times, traj=states[:, q:q+7])
    np.savez_compressed(dest/'hand_sim_trajectory.npz', time=times, pose_m=actual,
                        target_pose_m=command, full_joint_axis_angle=full, betas=beta)
    np.save(dest/'hand_betas.npy', beta)
