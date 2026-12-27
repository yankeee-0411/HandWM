"""Single-image MANO estimation with WiLoR (through the WiLoR-mini package)."""
import numpy as np

from handwm_interaction.hand_pose.geometry import fit_translation


def load_pipeline(device="cuda", dtype=None, verbose=True):
    """WiLoR-mini pipeline (hand detector + MANO regressor)."""
    import torch
    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
        WiLorHandPose3dEstimationPipeline,
    )

    # The focal length given here also controls the refinement network's feature
    # sampling and must stay at the training value (5000). The real calibration
    # is applied to the output projection only, per frame, in predict_frame.
    return WiLorHandPose3dEstimationPipeline(
        device=torch.device(device), dtype=dtype or torch.float32, focal_length=5000.0, verbose=verbose,
    )


def _extract(wilor_preds):
    joints = np.asarray(wilor_preds["pred_keypoints_3d"]).reshape(-1, 3)
    translation = np.asarray(wilor_preds["pred_cam_t_full"]).reshape(3)
    result = {
        "global_orient": np.asarray(wilor_preds["global_orient"]).reshape(3),
        "hand_pose": np.asarray(wilor_preds["hand_pose"]).reshape(15, 3),
        "betas": np.asarray(wilor_preds["betas"]).reshape(10),
        "pred_cam_t_full": translation,
        "native_joints": joints,
        "wrist_camera": joints[0] + translation,
    }
    if "pred_keypoints_2d" in wilor_preds:
        result["keypoints_2d"] = np.asarray(wilor_preds["pred_keypoints_2d"]).reshape(-1, 2)
    return result


def official_crop_box(bbox, rescale_factor=2.0):
    """WiLoR/HaMeR evaluation crop: expand to a 192:256 box, scale, make square.

    The backbone then drops 32 px on each side of the 256 px patch. Passing the
    result with rescale_factor=1 avoids a second expansion inside WiLoR-mini."""
    bbox = np.asarray(bbox, dtype=np.float64)
    center = (bbox[:2]+bbox[2:])/2
    width, height = bbox[2:]-bbox[:2]
    if width <= 0 or height <= 0:
        raise ValueError("empty hand bounding box")
    size = rescale_factor*max(width*256/192, height)
    return np.r_[center-size/2, center+size/2]


def predict_frame(pipe, image_rgb, intr_color, hand_conf=0.3):
    """MANO estimate of the right hand in one (H,W,3) uint8 RGB full image.

    Takes the largest right-hand detection. The camera translation is re-fitted
    to the predicted 2D keypoints under the calibrated intrinsics. All values
    are in the camera frame; `pred_cam_t_full` is a mesh offset, the wrist is
    native_joints[0] + pred_cam_t_full. Returns None without a detection."""
    pipe.FOCAL_LENGTH = intr_color["fx"] * pipe.IMAGE_SIZE / max(image_rgb.shape[:2])
    # Both the detector's numpy API and the pipeline's channel flip expect BGR.
    bgr = np.ascontiguousarray(image_rgb[..., ::-1])
    detected = pipe.hand_detector(bgr, conf=hand_conf, verbose=False)[0].boxes
    right = detected.cls.detach().cpu().numpy() >= 0.5
    boxes = detected.xyxy.detach().cpu().numpy()[right]
    if not len(boxes):
        return None
    area = (boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1])
    bbox = boxes[np.argmax(area)]
    detection = pipe.predict_with_bboxes(
        bgr, official_crop_box(bbox)[None], np.array([1.0]), rescale_factor=1.0,
    )[0]
    result = _extract(detection["wilor_preds"])
    result["bbox"] = bbox
    translation, _ = fit_translation(result["native_joints"], result["keypoints_2d"],
                                     intr_color, result["pred_cam_t_full"])
    result["pred_cam_t_full"] = translation
    result["wrist_camera"] = result["native_joints"][0] + translation
    return result
