#!/usr/bin/env python
"""Build the perturbed item JSONs for Hand2World's predict.py.

The original air-grab runs temporarily rewrote the example item JSONs (replacing
hand_video with the perturbed control video and renaming the item) without keeping
a copy; this script reconstructs those JSONs deterministically:

  examples/<sample>/hand_video.mp4  ->  perturbed_controls/<sample>_<tag>.mp4
  name  <sample>[_ar|_bidirectional] ->  <sample>_airgrab_<tag>

with scene_image / camera_file_path / text / fps / num_frames unchanged.
Run from the Hand2World repository root (or set HAND2WORLD_ROOT):

    python make_perturbed_items.py            # writes examples/airgrab_<mode>.json

Then generate with, e.g.:

    python predict.py --json_path examples/airgrab_ar.json --mode ar \
        --save_path outputs_perturb_airgrab
"""
import json
import os

ROOT = os.environ.get("HAND2WORLD_ROOT", "..")
TAGS = ["p1", "p2", "p3", "p4", "p5"]  # radial displacement magnitudes (px)


def build(mode: str):
    src = os.path.join(ROOT, "examples", f"{mode}.json")
    items = json.load(open(src))
    out = []
    for it in items:
        sample = it["name"].rsplit(f"_{mode}", 1)[0]
        for tag in TAGS:
            ctrl = os.path.join("perturbed_controls", f"{sample}_{tag}.mp4")
            if not os.path.exists(os.path.join(ROOT, ctrl)):
                print(f"[warn] missing {ctrl}, skipping")
                continue
            new = dict(it)
            new["name"] = f"{sample}_airgrab_{tag}"
            new["hand_video"] = ctrl
            out.append(new)
    dst = os.path.join(ROOT, "examples", f"airgrab_{mode}.json")
    json.dump(out, open(dst, "w"), indent=2)
    print(f"wrote {dst}: {len(out)} items")


if __name__ == "__main__":
    for mode in ("ar", "bidirectional"):
        src = os.path.join(ROOT, "examples", f"{mode}.json")
        if os.path.exists(src):
            build(mode)