import os
from pathlib import Path

import cv2
from PIL import Image


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _center_crop(image, target_height, target_width):
    width, height = image.size
    left = (width - target_width) // 2
    top = (height - target_height) // 2
    return image.crop((left, top, left + target_width, top + target_height))


def crop_and_resize(image, target_height, target_width):
    original_width, original_height = image.size
    if (original_height, original_width) == (target_height, target_width):
        return image

    scale = max(target_width / original_width, target_height / original_height)
    resized_width = round(original_width * scale)
    resized_height = round(original_height * scale)
    image = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    return _center_crop(image, target_height, target_width)


def _crop_to_multiple_of_16(image):
    width, height = image.size
    crop_width = (width // 16) * 16
    crop_height = (height // 16) * 16
    if crop_width == 0 or crop_height == 0:
        raise ValueError(f"Input frame is too small: {width}x{height}.")
    if (crop_width, crop_height) == (width, height):
        return image
    return _center_crop(image, crop_height, crop_width)


def _prepare_frame(frame, target_height=None, target_width=None):
    frame = frame.convert("RGB")
    if target_height is not None and target_width is not None:
        return crop_and_resize(frame, target_height, target_width)
    return _crop_to_multiple_of_16(frame)


def _load_image_frames(frame_paths, target_height, target_width):
    frames = []
    for frame_path in frame_paths:
        with Image.open(frame_path) as image:
            frames.append(_prepare_frame(image, target_height, target_width))
    return frames


def _load_video_frames(video_path, target_height, target_width, stride):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")

    frames = []
    frame_index = 0
    try:
        while True:
            success, frame_bgr = capture.read()
            if not success:
                break
            if frame_index % stride == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame = _prepare_frame(
                    Image.fromarray(frame_rgb), target_height, target_width
                )
                frames.append(frame)
            frame_index += 1
    finally:
        capture.release()

    names = [f"{index:06d}.png" for index in range(len(frames))]
    return frames, names


def load_media_list(input_source, tgt_h=None, tgt_w=None, stride=1):
    if stride < 1:
        raise ValueError("stride must be at least 1.")
    if (tgt_h is None) != (tgt_w is None):
        raise ValueError("tgt_h and tgt_w must be provided together.")

    if isinstance(input_source, (list, tuple)):
        frame_paths = [Path(path) for path in input_source][::stride]
        missing = [str(path) for path in frame_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Input frame not found: {missing[0]}")
        frames = _load_image_frames(frame_paths, tgt_h, tgt_w)
        frame_names = [path.name for path in frame_paths]
    else:
        input_path = Path(os.fspath(input_source)).expanduser()
        if input_path.is_dir():
            frame_paths = [
                path
                for path in sorted(input_path.iterdir())
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ][::stride]
            frames = _load_image_frames(frame_paths, tgt_h, tgt_w)
            frame_names = [path.name for path in frame_paths]
        elif input_path.is_file() and input_path.suffix.lower() in VIDEO_EXTENSIONS:
            frames, frame_names = _load_video_frames(input_path, tgt_h, tgt_w, stride)
        else:
            raise ValueError(
                "input_source must be a supported video file or an image directory."
            )

    if not frames:
        raise ValueError(f"No input frames found in: {input_source}")

    frame_width, frame_height = frames[0].size
    for index, frame in enumerate(frames[1:], start=1):
        if frame.size != (frame_width, frame_height):
            raise ValueError(
                f"Frame {index} has size {frame.size}, expected "
                f"{(frame_width, frame_height)}. Set --height and --width to normalize inputs."
            )

    return frames, frame_names, frame_height, frame_width
