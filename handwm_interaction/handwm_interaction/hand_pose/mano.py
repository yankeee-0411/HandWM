"""Thin wrapper around smplx.MANO (right hand) in DexYCB's parameterisation."""

import numpy as np
import torch

from handwm_interaction.data.dexycb import load_mano_pkl
from handwm_interaction.data.conventions import pca_to_axis_angle, split_pose_m

# MANO's 16-joint kinematic order: wrist (0), then three joints per finger in
# the order index, middle, pinky, ring, thumb.
KINEMATIC_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
FINGER_JOINT_NAMES = [
    "wrist",
    "index1", "index2", "index3",
    "middle1", "middle2", "middle3",
    "pinky1", "pinky2", "pinky3",
    "ring1", "ring2", "ring3",
    "thumb1", "thumb2", "thumb3",
]


class ManoLayer:
    def __init__(self, root, num_betas=10, flat_hand_mean=False):
        import smplx

        pkl, pkl_path = load_mano_pkl(root)
        self.hands_components = np.array(pkl["hands_components"])
        self.model = smplx.MANO(
            model_path=pkl_path, use_pca=False, num_betas=num_betas,
            flat_hand_mean=flat_hand_mean,
        )
        # Added by smplx to the 45 articulation values unless flat_hand_mean.
        self.hand_mean = self.model.hand_mean.detach().cpu().numpy()
        self.faces = self.model.faces

    def forward(self, pose_m, betas):
        """pose_m: (51,) or (B,51); betas: (10,) or (B,10). Returns numpy
        vertices (B,778,3) and joints (B,16,3)."""
        pose_m = np.atleast_2d(pose_m)
        betas = np.atleast_2d(betas)
        global_orient, pca_coeffs, transl = split_pose_m(pose_m)
        hand_aa = pca_to_axis_angle(pca_coeffs, self.hands_components)

        out = self.model(
            global_orient=torch.tensor(global_orient, dtype=torch.float32),
            hand_pose=torch.tensor(hand_aa, dtype=torch.float32),
            betas=torch.tensor(np.broadcast_to(betas, (pose_m.shape[0], betas.shape[-1])),
                               dtype=torch.float32),
            transl=torch.tensor(transl, dtype=torch.float32),
            return_verts=True,
        )
        return {
            "vertices": out.vertices.detach().numpy(),
            "joints": out.joints.detach().numpy(),
        }

    def rest_pose(self, betas):
        """Zero pose / orientation / translation for this shape."""
        return self.forward(np.zeros(51, dtype=np.float32), betas)

    def lbs_weights(self):
        """(778, 16) MANO skinning weights."""
        return self.model.lbs_weights.detach().numpy()
