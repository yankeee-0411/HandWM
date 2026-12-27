"""Overlay the (perturbed) hand control signal onto all air-grab generation videos.
Writes H.264 + yuv420p + faststart directly (web-preview friendly).
Output: outputs_perturb_overlay/<sample>_airgrab_<pK>_ctrl_overlay.mp4
Skips pairs whose generated video does not exist yet, so it can be re-run
as the generation batches finish.
"""
import os
import numpy as np
from imageio import get_writer

ROOT = os.environ.get("HAND2WORLD_ROOT", "..")
OUT = os.path.join(ROOT, "outputs_perturb_overlay")
os.makedirs(OUT, exist_ok=True)

SAMPLES = ["phone_use", "waffleiron_use", "espressomachine_grab",
           "microwave_grab", "mixer_use"]
TAGS = ["p1", "p2", "p3", "p4", "p5"]
ALPHA = 0.45
INSET_FRAC = 0.28   # corner inset height as fraction of frame height

import cv2

for sample in SAMPLES:
    for tag in TAGS:
        gen_path = os.path.join(ROOT, f"outputs_perturb/{sample}_airgrab_{tag}.mp4")
        ctl_path = os.path.join(ROOT, f"perturbed_controls/{sample}_{tag}.mp4")
        dst = os.path.join(OUT, f"{sample}_airgrab_{tag}_ctrl_overlay.mp4")
        if not (os.path.exists(gen_path) and os.path.exists(ctl_path)):
            continue
        if os.path.exists(dst) and os.path.getmtime(dst) > os.path.getmtime(gen_path):
            continue  # already up to date
        gen = cv2.VideoCapture(gen_path)
        ctl = cv2.VideoCapture(ctl_path)
        fps = gen.get(cv2.CAP_PROP_FPS) or 16
        w = int(gen.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(gen.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ih = int(h * INSET_FRAC)
        iw = int(w * INSET_FRAC * (w / h) / (w / h))  # keep control aspect: ih scaled
        iw = int(ih * (w / h))
        wtr = get_writer(dst, fps=fps, codec="libx264", quality=8,
                         ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p",
                                        "-preset", "slow", "-movflags", "+faststart"])
        n = 0
        while True:
            okg, g = gen.read()
            okc, c = ctl.read()
            if not okg or not okc:
                break
            ov = (g.astype(np.float32) * (1 - ALPHA) + c.astype(np.float32) * ALPHA).astype(np.uint8)
            mask = (c.max(axis=2) > 12)[:, :, None]
            frame = np.where(mask, ov, g)
            cs = cv2.resize(c, (iw, ih))
            frame[8:8 + ih, 8:8 + iw] = cv2.addWeighted(frame[8:8 + ih, 8:8 + iw], 0.25, cs, 0.75, 0)
            cv2.rectangle(frame, (8, 8), (8 + iw, 8 + ih), (255, 255, 255), 2)
            wtr.append_data(frame[..., ::-1])  # BGR -> RGB
            n += 1
        wtr.close()
        gen.release(); ctl.release()
        print(f"[ok] {sample}_{tag}  ({n} frames)")
