#!/usr/bin/env python
"""Render 3D hand+object trajectories of grasp_pairs9 (success | failure side by side).

Software rasterizer: painter's algorithm (depth-sorted cv2.fillPoly), flat shading,
object textured via its uv/texture_map.png. No GL needed.

Usage: python render_pair3d.py [--pairs 0,3,5] [--workers 4] [--stride 5]
Outputs: outputs/<object>_pair_3d.mp4 and outputs/<object>_poster.jpg
"""
import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

ROOT = "data/grasp_pairs_x/grasp_pairs9"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
MANO_DIR = "../hamer/_DATA/data/mano"

PW, PH = 640, 420          # panel size
FOV_DEG = 42.0
FPS = 32

# ---------------------------------------------------------------- one-time init
_MANO = None

def mano():
    global _MANO
    if _MANO is None:
        import torch, smplx
        torch.set_num_threads(1)
        _MANO = smplx.MANO(model_path=MANO_DIR, side="right", use_pca=False,
                           flat_hand_mean=False, dtype=torch.float32)
    return _MANO

def mano_mean():
    return mano().pose_mean.detach().cpu().numpy().astype(np.float32)

# ---------------------------------------------------------------- geometry load
def load_case(case_id, stride):
    import torch, trimesh
    from PIL import Image
    cd = os.path.join(ROOT, "cases", case_id)
    z = np.load(os.path.join(cd, "hand_sim_trajectory.npz"))
    ot = np.load(os.path.join(cd, "sim_object_trajectory.npz"))["traj"]
    idx = np.arange(0, len(z["time"]), stride)
    t = z["time"][idx]
    pose = z["pose_m"][idx].astype(np.float32)
    full_aa = z["full_joint_axis_angle"][idx].astype(np.float32) - mano_mean()[3:]
    betas = z["betas"].astype(np.float32)

    with torch.no_grad():
        out = mano()(global_orient=torch.from_numpy(pose[:, :3]),
                     hand_pose=torch.from_numpy(full_aa),
                     betas=torch.from_numpy(betas[None].repeat(len(idx), 0)),
                     transl=torch.from_numpy(pose[:, 48:]))
    hand_v = out.vertices.detach().cpu().numpy().astype(np.float32)   # (T,778,3)
    hand_f = mano().faces_tensor.detach().cpu().numpy()

    # object mesh + per-face texture color
    om = trimesh.load(os.path.join(cd, "mesh", "mesh_scaled.obj"), process=False)
    ov0 = om.vertices.astype(np.float32)
    of = om.faces.astype(np.int64)
    tex = np.asarray(Image.open(os.path.join(cd, "mesh", "texture_map.png")).convert("RGB"), dtype=np.float32) / 255.0
    if om.visual.uv is not None:
        uv = om.visual.uv.astype(np.float32)
        fu = uv[of].mean(1)
        px = np.clip((fu[:, 0] * tex.shape[1]).astype(int), 0, tex.shape[1] - 1)
        py = np.clip(((1 - fu[:, 1]) * tex.shape[0]).astype(int), 0, tex.shape[0] - 1)
        obj_color = tex[py, px]
    else:
        obj_color = np.full((len(of), 3), 0.7)

    # table
    tb = trimesh.load(os.path.join(cd, "observed_support.obj"), process=False)
    tb_v, tb_f = tb.vertices.astype(np.float32), tb.faces.astype(np.int64)

    # object trajectory -> per-frame verts (xyz + wxyz quat)
    q = ot[idx, 3:]
    w, x, y, qc = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(idx), 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + qc * qc); R[:, 0, 1] = 2 * (x * y - w * qc); R[:, 0, 2] = 2 * (x * qc + w * y)
    R[:, 1, 0] = 2 * (x * y + w * qc); R[:, 1, 1] = 1 - 2 * (x * x + qc * qc); R[:, 1, 2] = 2 * (y * qc - w * x)
    R[:, 2, 0] = 2 * (x * qc - w * y); R[:, 2, 1] = 2 * (y * qc + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    obj_v = np.einsum("tij,vj->tvi", R, ov0) + ot[idx, None, :3]

    # rise along gravity; world_up in exported optical frame (older failure-case
    # exports lack world_up -> derive from gravity_m_s2 = -9.81 * world_up)
    pp = json.load(open(os.path.join(cd, "physical_parameters.json")))
    if "world_up" in pp:
        wu = np.asarray(pp["world_up"], dtype=np.float64)
    else:
        wu = -np.asarray(pp["gravity_m_s2"], dtype=np.float64)
        wu /= np.linalg.norm(wu)
    rise_cm = ((ot[idx, :3] - ot[0, :3]) @ wu) * 100.0
    return dict(t=t, hand_v=hand_v, hand_f=hand_f, obj_v=obj_v, obj_f=of,
                obj_color=obj_color, tb_v=tb_v, tb_f=tb_f, rise=rise_cm)

# ---------------------------------------------------------------- camera
def fit_camera(trajs):
    pts = []
    for tr in trajs:
        pts.append(tr["hand_v"].reshape(-1, 3)[::37])
        pts.append(tr["obj_v"].reshape(-1, 3)[::37])
    P = np.concatenate(pts)
    lo, hi = P.min(0) - 0.05, P.max(0) + 0.05
    c = (lo + hi) / 2
    r = np.linalg.norm(hi - lo) / 2
    # 3/4 view from above: left(-x), up(-y), front(+z) of the optical-frame scene
    d = np.array([-0.40, -0.80, 0.45]); d /= np.linalg.norm(d)
    dist = r / np.tan(np.deg2rad(FOV_DEG) / 2) * 1.10
    campos = c + d * dist
    fwd = c - campos; fwd /= np.linalg.norm(fwd)
    upw = np.array([0., -1., 0.])                     # world up (optical frame)
    right = np.cross(fwd, upw); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return campos, right, up, fwd

# ---------------------------------------------------------------- rasterizer
def render_panel(tr, campos, Rrow, i):
    import cv2
    Rc = np.stack([Rrow[0], Rrow[1], Rrow[2]])        # right, up, forward rows
    f = PW / (2 * np.tan(np.deg2rad(FOV_DEG) / 2))
    parts = []
    # mesh pieces: (verts (N,3), faces, base colors (F,3), cull_backface)
    ov = tr["obj_v"][i]
    parts.append((tr["tb_v"], tr["tb_f"], np.full((len(tr["tb_f"]), 3), 0.30), False))
    parts.append((ov, tr["obj_f"], tr["obj_color"], True))
    parts.append((tr["hand_v"][i], tr["hand_f"], np.tile(np.array([0.93, 0.76, 0.66]), (len(tr["hand_f"]), 1)), False))

    polys, depths, colors = [], [], []
    for v, faces, col, cull in parts:
        rel = v - campos
        vc = rel @ Rc.T                                # camera frame: x right, y up, z forward
        z = vc[:, 2]
        sx = f * vc[:, 0] / np.maximum(z, 1e-6) + PW / 2
        sy = PH / 2 - f * vc[:, 1] / np.maximum(z, 1e-6)
        # face data
        p = np.stack([sx[faces], sy[faces]], axis=-1)  # (F,3,2)
        fd = z[faces].mean(1)
        n = np.cross(v[faces][:, 1] - v[faces][:, 0], v[faces][:, 2] - v[faces][:, 0])
        nl = np.linalg.norm(n, axis=1); nl[nl == 0] = 1; n /= nl[:, None]
        ldir = campos - v[faces].mean(1); ldir /= np.linalg.norm(ldir, axis=1)[:, None]
        lam = np.abs((n * ldir).sum(1))
        shade = (0.40 + 0.60 * lam)[:, None]
        keep = (fd > 0.1) & (p[:, :, 0].min(1) < PW) & (p[:, :, 0].max(1) > 0) & (p[:, :, 1].min(1) < PH) & (p[:, :, 1].max(1) > 0)
        if cull:  # backface cull for closed meshes (view dir ~ fwd)
            keep &= np.einsum("fc,fc->f", n, np.broadcast_to(-Rc[2], n.shape)) > 0
        polys.append(p[keep]); depths.append(fd[keep]); colors.append((col * shade)[keep])

    P = np.concatenate(polys); D = np.concatenate(depths); C = np.concatenate(colors)
    order = np.argsort(-D)                             # far -> near
    img = np.full((PH, PW, 3), 245, np.uint8)          # RGB canvas
    for j in order:
        c = C[j]
        cv2.fillPoly(img, [P[j].round().astype(np.int32)],
                     (int(255 * min(1, c[0])), int(255 * min(1, c[1])), int(255 * min(1, c[2]))),
                     lineType=cv2.LINE_AA)
    return img

# ---------------------------------------------------------------- compose
def draw_text(img, text, xy, size=16, color=(40, 40, 40)):
    from PIL import ImageDraw, ImageFont
    from matplotlib import font_manager as fm
    if not hasattr(draw_text, "_font") or draw_text._size != size:
        draw_text._font = ImageFont.truetype(fm.findfont("DejaVu Sans"), size)
        draw_text._size = size
    d = ImageDraw.Draw(img)
    d.text(xy, text, fill=color, font=draw_text._font)

def render_pair(args):
    pair_i, case_s, case_f, objname, offstr = args
    import imageio
    from PIL import Image
    os.makedirs(OUT, exist_ok=True)
    ts = load_case(case_s, STRIDE)
    tf = load_case(case_f, STRIDE)
    campos, r, u, f = fit_camera([ts, tf])
    T = len(ts["t"])
    mp4 = os.path.join(OUT, f"{objname}_pair_3d.mp4")
    w = imageio.get_writer(mp4, fps=FPS, codec="libx264", quality=8,
                           macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"])
    max_rise_s = float(np.max(ts["rise"])); max_rise_f = float(np.max(tf["rise"]))
    poster_frames = {}
    for i in range(T):
        a = render_panel(ts, campos, (r, u, f), i)
        b = render_panel(tf, campos, (r, u, f), i)
        canvas = np.full((PH + 34, PW * 2 + 12, 3), 255, np.uint8)
        canvas[34:, 4:4 + PW] = a; canvas[34:, PW + 8:PW * 2 + 8] = b
        im = Image.fromarray(canvas)                  # RGB
        draw_text(im, f"{objname}  SUCCESS  (wrist offset {offstr})  rise {ts['rise'][i]:+.1f} cm", (8, 8), 17, (20, 110, 40))
        draw_text(im, f"FAILURE  rise {tf['rise'][i]:+.1f} cm   t={ts['t'][i]:.2f}s", (PW + 16, 8), 17, (180, 30, 30))
        draw_text(im, f"max rise  S:{max_rise_s:.1f}cm  F:{max_rise_f:.1f}cm", (8, PH + 16), 14, (90, 90, 90))
        frame = np.asarray(im)
        w.append_data(frame)
        if poster_frames.get("contact") is None and ts["rise"][i] > 0.3:
            poster_frames["app"] = max(0, i - 20); poster_frames["contact"] = i
        if i == T - 1:
            poster_frames["end"] = i
    w.close()
    # poster: approach / contact / final  (success row, failure row)
    ks = [poster_frames.get("app", 0), poster_frames.get("contact", T // 2), T - 1]
    rows = []
    for tr in (ts, tf):
        row = []
        for i in ks:
            a = render_panel(tr, campos, (r, u, f), i)
            row.append(Image.fromarray(a))
        rows.append(row)
    pw = PW // 2; ph = PH // 2
    poster = Image.new("RGB", (pw * 3 + 8, (ph + 18) * 2 + 4), "white")
    for rix, row in enumerate(rows):
        for cix, cell in enumerate(row):
            poster.paste(cell.resize((pw, ph)), (cix * (pw + 2), rix * (ph + 18) + 18))
    from PIL import ImageDraw
    dr = ImageDraw.Draw(poster)
    dr.text((4, 2), f"{objname}  offset {offstr}  |  approach -> contact -> final   (top: success, bottom: failure)", fill=(30, 30, 30))
    poster.save(os.path.join(OUT, f"{objname}_poster.jpg"), quality=90)
    return f"{objname}: rise S {max_rise_s:.1f}cm / F {max_rise_f:.1f}cm, {T} frames -> {mp4}"

STRIDE = 5

def main():
    global STRIDE
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stride", type=int, default=5)
    args = ap.parse_args()
    STRIDE = args.stride
    pairs = json.load(open(os.path.join(ROOT, "pairs.json")))["pairs"]
    sel = range(len(pairs)) if args.pairs == "all" else [int(x) for x in args.pairs.split(",")]
    jobs = []
    for i in sel:
        p = pairs[i]
        off = p["offset_m"]
        mag = np.linalg.norm(off) * 1000
        jobs.append((i, os.path.basename(p["success"]), os.path.basename(p["failure"]),
                     p["object"], f"U{off[0]*1000:.1f} V{off[1]*1000:.1f} |{mag:.1f}|mm"))
    with Pool(args.workers) as pool:
        for msg in pool.imap_unordered(render_pair, jobs):
            print(msg, flush=True)

if __name__ == "__main__":
    main()
