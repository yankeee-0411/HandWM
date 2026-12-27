"""Quantify object motion in perturbed (air-grab) generations.

For each sample/perturbation: track the object across frames via template
matching (patch from frame 0 around the known object center), report its
displacement from the start pose at several frame indices. Baseline row =
the unperturbed generation.
"""
import cv2
import numpy as np
import os

ROOT = os.environ.get("HAND2WORLD_ROOT", "..")
OBJ_CENTER = {
    "phone_use": (330, 350),
    "waffleiron_use": (340, 320),
    "espressomachine_grab": (350, 220),
    "microwave_grab": (300, 240),
    "mixer_use": (350, 290),
}
CHECK_FRAMES = [0, 20, 40, 60, 78]
AR_FRAMES = [0, 40, 80, 120, 158]


def video_len(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def track(path, obj_xy, frames):
    """Return {frame_idx: (dx, dy, score)} of object displacement vs frame 0."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, f0 = cap.read()
    cap.release()
    if not ok:
        return None
    ox, oy = obj_xy
    half = 90  # 180x180 template around object
    x0, y0 = max(0, ox - half), max(0, oy - half)
    x1, y1 = min(f0.shape[1], ox + half), min(f0.shape[0], oy + half)
    tmpl = f0[y0:y1, x0:x1]
    th, tw = tmpl.shape[:2]
    out = {}
    for t in frames:
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            continue
        res = cv2.matchTemplate(fr, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        dx, dy = loc[0] - x0, loc[1] - y0
        out[t] = (dx, dy, score)
    return out


def main():
    rows = []
    for sample, obj in OBJ_CENTER.items():
        nf = 161 if sample in ("phone_use", "waffleiron_use") else 81
        frames = AR_FRAMES if nf == 161 else CHECK_FRAMES
        base_name = (f"{sample}_ar.mp4" if nf == 161
                     else "espressomachine_grab_bidir_ourtest.mp4" if sample == "espressomachine_grab"
                     else f"{sample}_bidirectional.mp4")
        vids = [("baseline", f"{ROOT}/outputs_our_run/{base_name}")]
        for k in ("p1", "p2", "p3", "p4", "p5"):
            vids.append((k, f"{ROOT}/outputs_perturb/{sample}_airgrab_{k}.mp4"))
        for tag, path in vids:
            if not os.path.exists(path):
                rows.append((sample, tag, "MISSING"))
                continue
            res = track(path, obj, frames)
            if res is None:
                rows.append((sample, tag, "READ_FAIL"))
                continue
            parts = []
            for t in frames:
                if t not in res:
                    continue
                dx, dy, s = res[t]
                d = np.hypot(dx, dy)
                parts.append(f"f{t}:({dx:+4d},{dy:+4d})|{d:3.0f}px|{s:.2f}")
            rows.append((sample, tag, "  ".join(parts)))
    print(f"{'sample':<22}{'run':<10}object displacement vs frame0 (dx,dy)|dist|matchscore")
    for s, tag, info in rows:
        print(f"{s:<22}{tag:<10}{info}")


if __name__ == "__main__":
    main()
