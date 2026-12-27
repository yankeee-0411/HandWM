"""Correspondence-Preserving 推理入口（DexYCB，唯一控制流 = mesh_color）。

与 evaluation_comb_dexycb.py 的差异: 5 路条件收敛为单路控制（黑底彩色手物渲染视频，
经 val filelist 的 controls.txt 借 normal 槽位读入像素流），在线 VAE 编码 + 非黑
区域 mask（与 encode_mesh_color_latents 同判据），传给 Correspondence pipeline。
"""
from typing import Any, Dict, List, Literal, Tuple
import pandas as pd
import os
import sys

import torch
from diffusers import (
    CogVideoXPipeline,
    CogVideoXDDIMScheduler,
    CogVideoXDPMScheduler,
    CogVideoXImageToVideoPipeline,
    CogVideoXVideoToVideoPipeline,
)

from diffusers.utils import export_to_video, load_image, load_video

import numpy as np
import random
import cv2
from pathlib import Path
import decord
from torchvision import transforms
from torchvision.transforms.functional import resize

import PIL.Image
from PIL import Image

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(current_dir, '..'))
from models.cogvideox_tracking import CogVideoXImageToVideoPipelineTracking, CogVideoXPipelineTracking, CogVideoXVideoToVideoPipelineTracking, CogVideoXTransformer3DModelTracking
from training.dataset import VideoDataset, VideoDatasetWithResizingTracking, HOIVideoDatasetResizing
from models.cogvideox_correspondence import CogVideoXImageToVideoPipelineCorrespondence, CogVideoXTransformer3DModelCorrespondence


def sample_from_dataset(
    data_root: str,
    caption_column: str,
    tracking_column: str,
    normal_column: str,
    depth_column: str,
    label_column: str,
    video_column: str,
    num_samples: int = -1,
    random_seed: int = 42,
    ordinal: bool = True,
    start_idx: int = 0,
    evaluation_dir: str = "evaluations",
    skip_existing: bool = True,
    indices_file: str = None
):
    """Sample from dataset"""
    dataset = HOIVideoDatasetResizing(
        data_root=data_root,
        caption_column=caption_column,
        tracking_column=tracking_column,
        normal_column=normal_column,
        depth_column=depth_column,
        label_column=label_column,
        video_column=video_column,
        initial_frames_num=1,
        max_num_frames=49,
        load_tensors=False,
        random_flip=None,
        frame_buckets=[49],
        image_to_video=True,
        height_buckets=[480],
        width_buckets=[720]
    )
    
    # Set random seed
    random.seed(random_seed)
    
    # Randomly sample from dataset
    total_samples = len(dataset)
    if ordinal:
        # num_samples < 0 means "everything from start_idx on"
        end_idx = total_samples if num_samples < 0 else min(start_idx + num_samples, total_samples)
        selected_indices = range(start_idx, end_idx)
    else:
        if num_samples == -1:
            # If num_samples is -1, process all samples
            selected_indices = range(total_samples)
        else:
            selected_indices = random.sample(range(total_samples), min(num_samples, total_samples))
    if indices_file:
        # 精确待办清单(全局 idx, 每行一个): 均衡续跑用, 覆盖上述窗口逻辑
        with open(indices_file) as f:
            selected_indices = [int(l.strip()) for l in f if l.strip()]
        print(f"[indices_file] {indices_file}: {len(selected_indices)} 个待办 idx")
    
    samples = []
    for idx in selected_indices:
        # 断点续跑：已生成过 generated_*.mp4 的样本在数据加载（CPU 重活）之前就跳过
        gen_path = os.path.join(data_root, evaluation_dir, "generated", f"generated_{idx:04d}.mp4")
        if skip_existing and os.path.exists(gen_path):
            print(f"Sample {idx} already exists, skipping...", flush=True)
            continue

        sample = dataset[idx]
        # Get data based on dataset.__getitem__ return value
        image = sample["image"]  # Already processed tensor
        video = sample["video"]  # Already processed tensor
        tracking_map = sample["tracking_map"]  # Already processed tensor
        tracking_image = sample["tracking_image"]  # Already processed tensor
        normal_map = sample["normal_map"]  # Already processed tensor
        normal_image = sample["normal_image"]  # Already processed tensor
        depth_map = sample["depth_map"]  # Already processed tensor
        depth_image = sample["depth_image"]  # Already processed tensor
        seg_mask = sample["seg_mask"]  # Already processed tensor
        seg_mask_image = sample["seg_mask_image"]  # Already processed tensor
        hand_keypoints = sample["hand_keypoints"]  # Already processed tensor
        hand_keypoints_image = sample["hand_keypoints_image"]  # Already processed tensor
        
        prompt = sample["prompt"]
        
        res = {
            "prompt": prompt,
            "video_frame": image,  # Get first frame
            "video": video,  # Complete video
            "tracking_map": tracking_map,  # Complete tracking maps
            "tracking_image": tracking_image,  # Get first tracking frame
            "normal_map": normal_map,  # Complete normal maps
            "normal_image": normal_image,  # Get first normal frame
            "depth_map": depth_map,  # Complete depth maps
            "depth_image": depth_image,  # Get first depth frame
            "seg_mask": seg_mask,  # Complete segmentation masks
            "seg_mask_image": seg_mask_image,  # Get first segmentation mask frame
            "hand_keypoints": hand_keypoints,  # Complete hand keypoints
            "hand_keypoints_image": hand_keypoints_image,  # Get first hand keypoints frame
            "height": sample["video_metadata"]["height"],
            "width": sample["video_metadata"]["width"],
            "idx": idx
        }
        
        yield res
        

def generate_video(
    prompt: str,
    model_path: str,
    tracking_path: str = None,
    output_path: str = "./output.mp4",
    image_or_video_path: str = "",
    num_inference_steps: int = 50,
    guidance_scale: float = 6.0,
    num_videos_per_prompt: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    generate_type: str = Literal["i2v", "i2vo"],  # i2v: image to video, i2vo: original CogVideoX-5b-I2V
    seed: int = 42,
    data_root: str = None,
    caption_column: str = None,
    control_column: str = None,
    video_column: str = None,
    num_samples: int = -1,
    evaluation_dir: str = "evaluations",
    fps: int = 8,
    transformer_path: str = None,
    ordinal: bool = True,
    start_idx: int = 0,
    device: str = "cuda",
    save_group: bool = True,
    save_gt: bool = True,
    mask_gate: str = "ckpt",
    indices_file: str = None,
):
    # device = "cuda" if torch.cuda.is_available() else "cpu"

    # If dataset parameters are provided, sample from dataset
    # samples = None

    if all([data_root, caption_column, video_column, control_column]):
        samples_iter = sample_from_dataset(
            data_root=data_root,
            caption_column=caption_column,
            tracking_column=None,
            video_column=video_column,
            normal_column=control_column,  # mesh_color 借 normal 槽位读入像素流
            depth_column=None,
            label_column=None,
            num_samples=num_samples,
            random_seed=seed,
            ordinal=ordinal,
            start_idx=start_idx,
            evaluation_dir=evaluation_dir,
            skip_existing=True,
            indices_file=indices_file
        )

    # Load model and data
    if generate_type == "i2v":
        if transformer_path:
            # diffusers lets from_pretrained kwargs override config.json, so `use_mask_gate`
            # is only passed when the caller explicitly asks for a different setting.
            gate_override = {} if mask_gate == "ckpt" else {"use_mask_gate": mask_gate == "on"}
            transformer = CogVideoXTransformer3DModelCorrespondence.from_pretrained(
                transformer_path, torch_dtype=dtype, num_tracking_blocks=12,
                **gate_override)
            print(f"[model] use_bidirectional={transformer.use_bidirectional} "
                  f"use_mask_gate={transformer.use_mask_gate} (mask_gate={mask_gate})", flush=True)
        pipe = CogVideoXImageToVideoPipelineCorrespondence.from_pretrained(model_path, 
                                                                    transformer=transformer,
                                                                    torch_dtype=dtype)
        # if not samples:
        #     image = load_image(image=image_or_video_path)
        #     height, width = image.height, image.width
    else:
        pipe = CogVideoXImageToVideoPipeline.from_pretrained("THUDM/CogVideoX-5b-I2V", torch_dtype=dtype)
        # if not samples:
        #     image = load_image(image=image_or_video_path)
        #     height, width = image.height, image.width

    # Set model parameters
    pipe.to(device, dtype=dtype)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    pipe.transformer.eval()
    pipe.text_encoder.eval()
    pipe.vae.eval()
    pipe.transformer.gradient_checkpointing = False
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")

    # Generate video
    # if samples:
    from tqdm import tqdm
    for i, sample in tqdm(enumerate(samples_iter), desc="Samples Num:"):
        # 断点续跑：已生成过 generated_*.mp4 的样本直接跳过（文件名与下方 output_name 一致）
        output_dir = os.path.join(data_root, evaluation_dir)
        idx = sample["idx"]
        output_name = f"{idx:04d}.mp4"
        if os.path.exists(os.path.join(output_dir, "generated", f"generated_{output_name}")):
            print(f"Sample {idx} already exists, skipping generate...", flush=True)
            continue
        else:
            print(f"Generating sample {idx}...")

        print(f"Prompt: {sample['prompt'][:50]}")
        video_frame = sample["video_frame"].to(device=device, dtype=dtype)
        video = sample["video"].to(device=device, dtype=dtype)
        
        # mesh_color 借 normal 槽位: 控制流像素 + 首帧
        control_maps = sample["normal_map"].to(device=device, dtype=dtype)
        control_images = sample["normal_image"].to(device=device, dtype=dtype)
        # VAE
        print("encoding control maps")
        control_video = control_maps
        control_maps = control_maps.unsqueeze(0)
        control_maps = control_maps.permute(0, 2, 1, 3, 4)  # [B, C, F, H, W]

        with torch.no_grad():
            control_latent_dist = pipe.vae.encode(control_maps).latent_dist
            control_maps = control_latent_dist.sample() * pipe.vae.config.scaling_factor
            control_maps = control_maps.permute(0, 2, 1, 3, 4)  # [B, F, C, H, W]

        # 非黑 mask: 与 encode_mesh_color_latents.control_mask_from_video 同一判据与池化
        nonblack = (control_video > -0.94).any(dim=1)  # (F,H,W)
        f0 = nonblack[0].unsqueeze(0)
        rest = nonblack[1:].reshape(nonblack.shape[0] // 4, 4, *nonblack.shape[1:]).amax(dim=1)
        grouped = torch.cat([f0, rest], dim=0)
        hh, ww = grouped.shape[1], grouped.shape[2]
        control_mask = grouped.reshape(grouped.shape[0], hh // 16, 16, ww // 16, 16).amax(dim=(2, 4))
        control_mask = control_mask.unsqueeze(0).unsqueeze(0).to(device=device, dtype=dtype)  # [1,1,F,h,w]

        pipeline_args = {
            "prompt": sample["prompt"],
            "negative_prompt": "The video is not of a high quality, it has a low resolution. Watermark present in each frame. The background is solid. Strange body and strange trajectory. Distortion.",
            "num_inference_steps": num_inference_steps,
            "num_frames": 49,
            "use_dynamic_cfg": True,
            "guidance_scale": guidance_scale,
            "generator": torch.Generator(device=device).manual_seed(seed),
            "height": sample["height"],
            "width": sample["width"]
        }

        pipeline_args["image"] = (video_frame + 1.0) / 2.0

        if control_column and generate_type == "i2v":
            pipeline_args["control_maps"] = control_maps
            pipeline_args["control_image"] = (control_images + 1.0) / 2.0
            pipeline_args["control_mask"] = control_mask
            
        with torch.no_grad():
            video_generate = pipe(**pipeline_args).frames[0]

        output_file = os.path.join(output_dir, output_name)
        os.makedirs(output_dir, exist_ok=True)
        export_comb_video(video_generate, video, [control_video], output_file, fps=fps,
                          save_group=save_group, save_gt=save_gt)
            
    # else:
    #     pipeline_args = {
    #         "prompt": prompt,
    #         "num_videos_per_prompt": num_videos_per_prompt,
    #         "num_inference_steps": num_inference_steps,
    #         "num_frames": 49,
    #         "use_dynamic_cfg": True,
    #         "guidance_scale": guidance_scale,
    #         "generator": torch.Generator().manual_seed(seed),
    #     }

    #     pipeline_args["video"] = video
    #     pipeline_args["image"] = image
    #     pipeline_args["height"] = height
    #     pipeline_args["width"] = width

    #     if tracking_path and generate_type == "i2v":
    #         tracking_maps = load_video(tracking_path)
    #         tracking_maps = torch.stack([
    #             torch.from_numpy(np.array(frame)).permute(2, 0, 1).float() / 255.0 
    #             for frame in tracking_maps
    #         ]).to(device=device, dtype=dtype)
            
    #         tracking_video = tracking_maps
    #         tracking_maps = tracking_maps.unsqueeze(0)
    #         tracking_maps = tracking_maps.permute(0, 2, 1, 3, 4)
    #         with torch.no_grad():
    #             tracking_latent_dist = pipe.vae.encode(tracking_maps).latent_dist
    #             tracking_maps = tracking_latent_dist.sample() * pipe.vae.config.scaling_factor
    #             tracking_maps = tracking_maps.permute(0, 2, 1, 3, 4)
            
    #         pipeline_args["tracking_maps"] = tracking_maps
    #         pipeline_args["tracking_image"] = tracking_maps[:, :1]

    #     with torch.no_grad():
    #         video_generate = pipe(**pipeline_args).frames[0]

    #     output_dir = os.path.join(data_root, evaluation_dir)
    #     output_name = f"{os.path.splitext(os.path.basename(image_or_video_path))[0]}.mp4"
    #     output_file = os.path.join(output_dir, output_name)
    #     os.makedirs(output_dir, exist_ok=True)
    #     export_comb_video(video_generate, video, tracking_video, output_file, fps=fps)

def create_frame_grid(frames: List[np.ndarray], interval: int = 9, max_cols: int = 7) -> np.ndarray:
    """
    Arrange video frames into a grid image by sampling at intervals
    
    Args:
        frames: List of video frames
        interval: Sampling interval
        max_cols: Maximum number of frames per row
    
    Returns:
        Grid image array
    """
    # Sample frames at intervals
    sampled_frames = frames[::interval]
    
    # Calculate number of rows and columns
    n_frames = len(sampled_frames)
    n_cols = min(max_cols, n_frames)
    n_rows = (n_frames + n_cols - 1) // n_cols
    
    # Get height and width of single frame
    frame_height, frame_width = sampled_frames[0].shape[:2]
    
    # Create blank canvas
    grid = np.zeros((frame_height * n_rows, frame_width * n_cols, 3), dtype=np.uint8)
    
    # Fill frames
    for idx, frame in enumerate(sampled_frames):
        i = idx // n_cols
        j = idx % n_cols
        grid[i*frame_height:(i+1)*frame_height, j*frame_width:(j+1)*frame_width] = frame
    
    return grid

def export_comb_video(
        generate_frames: List[PIL.Image.Image],
        gt_video: torch.Tensor,
        condition_video_list: List[torch.Tensor],
        output_video_path: str,
        fps: int = 8,
        save_group: bool = True,
        save_gt: bool = True,
    ):
    """Export the per-sample outputs of one inference step.

    - `generated/` is always written (every metric driver reads it).
    - `gt/` holds the reference videos; `evaluate_metrics_dexycb.py` evaluates
      the *intersection* of generated/ and gt/, so skipping gt/ makes all
      downstream metrics silently report zero samples.
    - `group/` is a debug-only side-by-side grid (generated | gt | conditions).
    """
    import imageio
    import os

    # Create subdirectories
    base_dir = os.path.dirname(output_video_path)
    filename = os.path.basename(output_video_path)
    generated_dir = os.path.join(base_dir, "generated")
    group_dir = os.path.join(base_dir, "group")
    gt_dir = os.path.join(base_dir, "gt")

    # generated-only fast path (large-scale regeneration; metrics impossible)
    if not save_gt and not save_group:
        os.makedirs(generated_dir, exist_ok=True)
        gen_video_path = os.path.join(generated_dir, f"generated_{filename}")
        with imageio.get_writer(gen_video_path, fps=fps) as writer:
            for frame in generate_frames:
                writer.append_data(np.array(frame))
        return gen_video_path

    os.makedirs(generated_dir, exist_ok=True)
    if save_group:
        os.makedirs(group_dir, exist_ok=True)
    if save_gt:
        os.makedirs(gt_dir, exist_ok=True)

    # Convert original video tensor to numpy array and adjust format
    gt_frames = []
    for frame in gt_video:
        frame = frame.permute(1,2,0).to(dtype=torch.float32,device="cpu").numpy()
        frame = ((frame + 1.0) * 127.5).astype(np.uint8)
        gt_frames.append(frame)
    
    condition_frames_list = []
    for condition_video in condition_video_list:
        condition_frames = []
        for frame in condition_video:
            frame = frame.permute(1,2,0).to(dtype=torch.float32,device="cpu").numpy()
            frame = ((frame + 1.0) * 127.5).astype(np.uint8)
            condition_frames.append(frame)
        condition_frames_list.append(condition_frames)
    
    # Ensure all videos have same number of frames
    num_frames = min(len(generate_frames), len(gt_frames))
    for condition_frames in condition_frames_list:
        num_frames = min(num_frames, len(condition_frames))
    
    generate_frames = generate_frames[:num_frames]
    gt_frames = gt_frames[:num_frames]
    for i in range(len(condition_frames_list)):
        condition_frames_list[i] = condition_frames_list[i][:num_frames]
    
    # Convert generated PIL images to numpy arrays
    generate_frames_np = [np.array(frame) for frame in generate_frames]

    # Save generated video separately to generated folder
    gen_video_path = os.path.join(generated_dir, f"generated_{filename}")
    with imageio.get_writer(gen_video_path, fps=fps) as writer:
        for frame in generate_frames_np:
            writer.append_data(frame)

    # Save the reference video to gt folder (required by every metric driver).
    # Resize gt to the generated resolution: metrics require matching gen/gt sizes, and datasets whose
    # source clips are not already 720x480 (e.g. OakInk2 848x480) would otherwise break evaluate_metrics.
    if save_gt:
        gt_hw = generate_frames_np[0].shape[:2] if generate_frames_np else None
        gt_video_path = os.path.join(gt_dir, f"gt_{filename}")
        with imageio.get_writer(gt_video_path, fps=fps) as writer:
            for frame in gt_frames:
                if gt_hw is not None and frame.shape[:2] != gt_hw:
                    frame = np.array(Image.fromarray(frame).resize((gt_hw[1], gt_hw[0])))
                writer.append_data(frame)

    # Concatenate frames vertically and save the debug side-by-side grid
    if save_group:
        concat_frames = []
        for i in range(num_frames):
            gen_frame = generate_frames_np[i]
            gt_frame = gt_frames[i]

            width = min(gen_frame.shape[1], gt_frame.shape[1])
            height = gt_frame.shape[0]

            gen_frame = Image.fromarray(gen_frame).resize((width, height))
            gen_frame = np.array(gen_frame)
            gt_frame = Image.fromarray(gt_frame).resize((width, height))
            gt_frame = np.array(gt_frame)

            condition_frame_list = []
            control_raw_list = []
            for condition_frames in condition_frames_list:
                condition_frame = condition_frames[i]
                # 原始控制信号一格（mesh_color，黑底彩色手物渲染）
                control_raw_list.append(np.array(Image.fromarray(condition_frame).resize((width, height))))
                # alpha blend condition frame and gt_frame
                condition_frame = cv2.addWeighted(gen_frame, 0.5, condition_frame, 0.5, 0)
                condition_frame = Image.fromarray(condition_frame).resize((width, height))
                condition_frame = np.array(condition_frame)
                condition_frame_list.append(condition_frame)

            concat_frame = np.concatenate([gen_frame, gt_frame] + condition_frame_list + control_raw_list, axis=1)
            concat_frames.append(concat_frame)

        # Save concatenated frames to group folder
        group_video_path = os.path.join(group_dir, f"group_{filename}")
        with imageio.get_writer(group_video_path, fps=fps) as writer:
            for frame in concat_frames:
                writer.append_data(frame)

        return group_video_path

    return gen_video_path
