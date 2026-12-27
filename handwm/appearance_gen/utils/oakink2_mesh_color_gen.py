"""OakInk2「手+物体 mesh 彩色渲染」视频（黑底，correspondence 训练控制流）。

与 dexycb_mesh_color_gen.py 同配方（hamer3 环境，EGL offscreen）:
  ambient=(1,1,1) 且零光源 = 无光照渲染（物体=首帧 RGB 烘焙顶点色，手=固定 Lambert x 肤色），
  顶点色预 ^GAMMA 抵消 pyrender 输出 pow(1/2.2)，CV2GL(diag(1,-1,-1)) 翻转顶点 + 相机恒等 +
  原始 CV 内参，烘焙不可见顶点 cKDTree 4-NN 扩散。
差异（OakInk2 口径）:
  1. 相机逐帧 world->cam（cam_extr[role][fid]），内参逐帧读 cam_intr[role][fid]，848x480 原生分辨率；
  2. MANO 为 hamer_annotation wrapper（flat_hand_mean=True，quat wxyz->xyzw，pose2rot=False），
     与 scripts/oakink2/oakink2_mano_kpts.py 同数学（已实证）；双手都渲染，同一肤色；
  3. 物体 mesh = object_repair/align_ds/{obj_id}/*.obj，逐帧 obj_transf[obj_id][fid]（world 4x4）；
  4. 烘焙可见性 = 场景联合深度（全部物体+双手白模）自遮挡门控（无 GT seg，替代 dexycb 的 seg==yid 门控）；
  5. 帧序 = oakink2_clips_gen.py 的 units.json（49 连续 PNG，帧号即 anno 索引）。

输出: data/oakink2_mesh_color/{seq}/{serial}/{clip}/mesh_color.mp4（848x480, 15fps, 49 帧）
幂等: 已存在且帧数=49 则 skip。分片: --shard_idx/--num_shards 取模分片（EGL_DEVICE_ID 由 runner 轮询）。
smoke: --units seq/serial/clip ... --snap 写 _vis/ 左 GT 右渲染对照。

运行（hamer3 环境，照 run_mesh_color_oakink2.sh）:
  EGL_DEVICE_ID=0 python \
      appearance_gen/utils/oakink2_mesh_color_gen.py \
      --units scene_01__A001++seq__5ad66440a8b11dd306f3__2023-04-27-19-41-45/104422071041/1 --snap
"""
import argparse
import glob
import json
import os
import pickle
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pyrender
import torch
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tqdm import tqdm

sys.path.insert(0, "../hamer")
from hamer.models.mano_wrapper import MANO  # noqa: E402

VIDEO_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oakink2_videos.txt")
OAKINK2_DATA_ROOT = "data/OakInk-v2_extracted/data"
ANNO_ROOT = "data/OakInk-v2/anno_preview"
OBJECT_REPAIR_ROOT = "data/OakInk-v2_extracted/object_repair_dir/object_repair/align_ds"
MANO_DIR = "../hamer/_DATA/data/mano"
CLIPS_ROOT = "data/oakink2_clips"
OUT_ROOT_DEFAULT = "data/oakink2_mesh_color"

IMG_W, IMG_H = 848, 480
FPS = 15
N_FRAMES = 49
CV2GL = np.diag([1.0, -1.0, -1.0])
SKIN_RGB = np.array([250, 200, 180], np.float64)    # 手肤色 (RGB, 0-255)
HAND_LIGHT = np.array([0.4, 0.8, 0.6], np.float64)  # GL 系方向光，固定常数
GAMMA = 2.2      # 抵消 pyrender 输出 pow(1/2.2)
BAKE_EPS = 0.02  # 烘焙可见性深度容差(米)
FILL_K = 4       # 不可见顶点兜底的近邻数
OUT_NAME = "mesh_color.mp4"

_ANNO_CACHE = {}
_MANO_CACHE = {}
_OBJ_CACHE = {}


def parse_units():
    units = []
    with open(VIDEO_LIST) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rel = line.split("videos/", 1)[1]
            seq, serial, clip = rel.split("/")[:3]
            units.append((i, seq, serial, int(clip), i >= 3000))
    return units


def load_anno(seq):
    if seq not in _ANNO_CACHE:
        _ANNO_CACHE[seq] = pickle.load(open(os.path.join(ANNO_ROOT, seq + ".pkl"), "rb"))
    return _ANNO_CACHE[seq]


def _mano_batch_world(side, anno, frame_ids):
    """批量 MANO 前向：F 帧一次调用替代逐帧 F 次（与逐帧数学一致，已 A/B 验证 diff=0）。
    返回 (verts (F,778,3), joints (F,21,3), 有 mano 的帧号集合)，世界系（根归零 + tsl）。"""
    prefix = side + "__"
    have = [f for f in frame_ids
            if f in anno["raw_mano"] and prefix + "pose_coeffs" in anno["raw_mano"][f]]
    if not have:
        return None, None, have
    q = np.stack([anno["raw_mano"][f][prefix + "pose_coeffs"][0].numpy().astype(np.float64)[:, [1, 2, 3, 0]]
                  for f in have])                                                   # (F,16,4) wxyz
    R = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(len(have), 16, 3, 3)
    betas = torch.tensor(np.stack([anno["raw_mano"][f][prefix + "betas"][0].numpy()
                                   for f in have]), dtype=torch.float32)
    tsl = np.stack([anno["raw_mano"][f][prefix + "tsl"][0].numpy().astype(np.float64)
                    for f in have])
    with torch.no_grad():
        out = mano_layer(side)(
            betas=betas,
            global_orient=torch.tensor(R[:, :1], dtype=torch.float32),
            hand_pose=torch.tensor(R[:, 1:], dtype=torch.float32),
            pose2rot=False, return_verts=True)
    joints = out.joints.numpy().astype(np.float64)      # (F,21,3)
    verts = out.vertices.numpy().astype(np.float64)     # (F,778,3)
    shift = tsl[:, None, :] - joints[:, :1, :]          # 根关节归零 + tsl
    return verts + shift, joints + shift, have


def mano_layer(side):
    if side not in _MANO_CACHE:
        _MANO_CACHE[side] = MANO(MANO_DIR, is_rhand=(side == "rh"), use_pca=False, flat_hand_mean=True)
    return _MANO_CACHE[side]


def hand_verts_world(side, pv):
    """anno raw_mano 条目 -> (verts(778,3), joints(21,3)) 世界系（root 归零 + tsl，同 mano_kpts.py）。"""
    q = pv[f"{side}__pose_coeffs"][0].numpy().astype(np.float64)[:, [1, 2, 3, 0]]
    R = Rotation.from_quat(q).as_matrix()
    layer = mano_layer(side)
    with torch.no_grad():
        out = layer(
            betas=torch.tensor(pv[f"{side}__betas"][0].numpy()[None], dtype=torch.float32),
            global_orient=torch.tensor(R[:1][None], dtype=torch.float32),
            hand_pose=torch.tensor(R[1:][None], dtype=torch.float32),
            pose2rot=False, return_verts=True)
    verts = out.vertices[0].numpy()
    joints = out.joints[0].numpy()
    tsl = pv[f"{side}__tsl"][0].numpy().astype(np.float64)
    shift = tsl - joints[:1]
    return verts + shift, joints + shift


def load_object_mesh(obj_id):
    if obj_id not in _OBJ_CACHE:
        obj_file = glob.glob(os.path.join(OBJECT_REPAIR_ROOT, obj_id, "*.obj"))[0]
        _OBJ_CACHE[obj_id] = trimesh.load(obj_file, process=False)
    return _OBJ_CACHE[obj_id]


def unit_frame_ids(seq, serial, clip):
    """units.json 台账优先；缺失时按与 clips_gen 相同规则重算。"""
    units_json = os.path.join(CLIPS_ROOT, seq, serial, str(clip), "units.json")
    if os.path.exists(units_json):
        return json.load(open(units_json))["frame_ids"]
    pngs = sorted(f for f in os.listdir(os.path.join(OAKINK2_DATA_ROOT, seq, serial)) if f.endswith(".png"))
    start = clip * N_FRAMES  # clip 为 0 基块号（与 oakink2_clips_gen 同口径）
    block = pngs[start:start + N_FRAMES]
    if len(block) < N_FRAMES:
        raise RuntimeError(f"pngs 不足: {seq}/{serial}/{clip} {len(block)}")
    return [int(os.path.splitext(f)[0]) for f in block]


def make_baked_mesh(verts_cv, faces, rgba):
    """顶点色 mesh（GL 系）。注意: ColorVisuals 第二位置参数是 face_colors，必须关键字传 vertex_colors。"""
    tm = trimesh.Trimesh(verts_cv @ CV2GL.T, faces, process=False)
    tm.visual = trimesh.visual.ColorVisuals(tm, vertex_colors=rgba)
    mesh = pyrender.Mesh.from_trimesh(tm, smooth=True)
    for prim in mesh.primitives:
        prim.material.alphaMode = "OPAQUE"
    return mesh


def white_mesh(verts_cv, faces):
    tm = trimesh.Trimesh(verts_cv @ CV2GL.T, faces, process=False)
    mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[1.0, 1.0, 1.0, 1.0], metallicFactor=0.0, roughnessFactor=1.0)
    return pyrender.Mesh.from_trimesh(tm, material=mat)


def _bilinear_sample(img, u, v):
    u = np.clip(u, 0, IMG_W - 1)
    v = np.clip(v, 0, IMG_H - 1)
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    u1 = np.minimum(u0 + 1, IMG_W - 1)
    v1 = np.minimum(v0 + 1, IMG_H - 1)
    du = (u - u0)[:, None]
    dv = (v - v0)[:, None]
    return (img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u1] * du * (1 - dv)
            + img[v1, u0] * (1 - du) * dv + img[v1, u1] * du * dv)


def _fill_invisible(verts_local, ok, colors):
    if ok.all():
        return colors
    if not ok.any():
        return np.full_like(colors, colors.mean(axis=0))
    k = min(FILL_K, int(ok.sum()))
    d, idx = cKDTree(verts_local[ok]).query(verts_local[~ok], k=k)
    if k == 1:
        d = d[:, None]
        idx = idx[:, None]
    w = 1.0 / np.maximum(d, 1e-6)
    colors[~ok] = (colors[ok][idx] * w[..., None]).sum(axis=1) / w.sum(axis=1, keepdims=True)
    return colors


class Oakink2Renderer:
    """单单位渲染器：848x480 OffscreenRenderer + 逐帧内参相机 + 双手 MANO + 物体烘焙。"""

    def __init__(self, seq, serial, anno):
        self.seq, self.serial = seq, serial
        self.role = anno["cam_def"][serial]
        self.obj_meshes = {oid: load_object_mesh(oid) for oid in anno["obj_list"]}
        self.renderer = pyrender.OffscreenRenderer(IMG_W, IMG_H)

    def close(self):
        self.renderer.delete()

    def frame_camera(self, E, K):
        scene = pyrender.Scene(bg_color=[0, 0, 0, 1.0], ambient_light=np.ones(3))
        cam = pyrender.IntrinsicsCamera(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
        scene.add(cam, pose=np.eye(4))
        return scene, cam

    def world_verts_cv(self, verts_w, E):
        """世界系顶点 -> 相机系（E 为 world->cam 4x4）。"""
        return verts_w @ E[:3, :3].T + E[:3, 3]

    def obj_verts_cv(self, obj_id, fid, E):
        mesh = self.obj_meshes[obj_id]
        T = np.asarray(self.anno_ref["obj_transf"][obj_id][fid], dtype=np.float64)
        verts_w = np.asarray(mesh.vertices) @ T[:3, :3].T + T[:3, 3]
        return self.world_verts_cv(verts_w, E), np.asarray(mesh.faces)

    def combined_depth(self, parts):
        """全部白模的联合深度（背景 0），烘焙可见性门控用。"""
        scene = pyrender.Scene(bg_color=[0, 0, 0, 1.0], ambient_light=np.ones(3))
        scene.add(self._cam, pose=np.eye(4))
        for verts_cv, faces in parts:
            scene.add(white_mesh(verts_cv, faces))
        return self.renderer.render(scene)[1]

    def hand_rgba(self, verts_gl):
        """肤色 x 固定常数 Lambert（法线在 GL 系取，逐帧重算），与 dexycb 同式。"""
        n = trimesh.Trimesh(verts_gl, mano_layer("rh").faces, process=False).vertex_normals
        l = HAND_LIGHT / np.linalg.norm(HAND_LIGHT)
        sh = np.clip(0.45 + 0.35 * np.maximum(n @ l, 0) + 0.30 * n[:, 2], 0, 1)
        lin = (SKIN_RGB[None, :] / 255.0 * sh[:, None]) ** GAMMA
        return np.concatenate([(lin * 255).astype(np.uint8),
                               np.full((len(verts_gl), 1), 255, np.uint8)], axis=1)


def process_unit(unit, clips_root, out_root, snap=False):
    row_idx, seq, serial, clip, _ = unit
    out_dir = os.path.join(out_root, seq, serial, str(clip))
    out_path = os.path.join(out_dir, OUT_NAME)
    src_mp4 = os.path.join(clips_root, seq, serial, str(clip), "video.mp4")
    frame_ids = unit_frame_ids(seq, serial, clip)
    if os.path.exists(out_path):
        cap = cv2.VideoCapture(out_path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n == N_FRAMES:
            return "skip", "已存在且帧数对齐"
    anno = load_anno(seq)
    rend = Oakink2Renderer(seq, serial, anno)
    try:
        fid0 = frame_ids[0]
        E0 = np.asarray(anno["cam_extr"][rend.role][fid0], dtype=np.float64)
        K0 = np.asarray(anno["cam_intr"][rend.role][fid0], dtype=np.float64)
        rend._cam = rend.frame_camera(E0, K0)[1]
        rend.anno_ref = anno

        # 首帧装配（手 + 物体，camera 系）并读 GT RGB 烘焙
        # 批量 MANO 前向：每手一次调用覆盖全部 49 帧（2026-10-15 加速，与逐帧 diff=0）
        v_sl = {side: None for side in ("rh", "lh")}
        j_sl = {side: None for side in ("rh", "lh")}
        have_s = {}
        pv0 = anno["raw_mano"].get(fid0)
        for side in ("rh", "lh"):
            v_sl[side], j_sl[side], have_s[side] = _mano_batch_world(side, anno, frame_ids)
        hands0, objs0 = [], []
        if pv0 is not None:
            for side in ("rh", "lh"):
                if fid0 not in have_s[side]:
                    continue
                verts_w = v_sl[side][frame_ids.index(fid0)]
                hands0.append((rend.world_verts_cv(verts_w, E0), mano_layer(side).faces, None))
        for obj_id in anno["obj_list"]:
            verts_cv, faces = rend.obj_verts_cv(obj_id, fid0, E0)
            objs0.append((verts_cv, faces, obj_id))
        png0 = os.path.join(OAKINK2_DATA_ROOT, seq, serial,
                            "{:06d}.png".format(fid0))
        rgb0 = cv2.cvtColor(cv2.imread(png0), cv2.COLOR_BGR2RGB)

        # 烘焙：逐物体（联合深度门控；uv = K @ cam 像素坐标）
        scene_depth = rend.combined_depth([(v, f) for v, f, _ in hands0 + objs0])
        bake = {}
        for obj_id, (verts_cv, faces, _) in zip(anno["obj_list"], objs0):
            verts_local = np.asarray(rend.obj_meshes[obj_id].vertices)
            z = verts_cv[:, 2]
            P = verts_cv @ K0.T
            uv = P[:, :2] / np.clip(P[:, 2], 1e-9, None)[:, None]
            iu = np.round(uv[:, 0]).astype(int)
            iv = np.round(uv[:, 1]).astype(int)
            inb = (z > 0) & (iu >= 0) & (iu < IMG_W) & (iv >= 0) & (iv < IMG_H)
            ok = np.zeros(len(verts_local), bool)
            ok[inb] = ((scene_depth[iv[inb], iu[inb]] > 0)
                       & (verts_cv[inb, 2] <= scene_depth[iv[inb], iu[inb]] + BAKE_EPS))
            colors = _bilinear_sample(rgb0.astype(np.float64), uv[:, 0], uv[:, 1])
            colors = _fill_invisible(verts_local, ok, colors)
            lin = np.clip(colors / 255.0, 0, 1) ** GAMMA
            bake[obj_id] = np.concatenate(
                [(lin * 255).astype(np.uint8),
                 np.full((len(verts_local), 1), 255, np.uint8)], axis=1)

        hand_faces = {side: mano_layer(side).faces for side in ("rh", "lh")}
        os.makedirs(out_dir, exist_ok=True)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (IMG_W, IMG_H))
        vis_frames = {}
        for i, fid in enumerate(frame_ids):
            E = np.asarray(anno["cam_extr"][rend.role][fid], dtype=np.float64)
            K = np.asarray(anno["cam_intr"][rend.role][fid], dtype=np.float64)
            rend._cam = rend.frame_camera(E, K)[1]
            scene = pyrender.Scene(bg_color=[0, 0, 0, 1.0], ambient_light=np.ones(3))
            scene.add(rend._cam, pose=np.eye(4))
            pv = anno["raw_mano"].get(fid)
            if pv is not None:
                for side in ("rh", "lh"):
                    if fid not in have_s[side]:
                        continue
                    k = frame_ids.index(fid)
                    verts_cv = rend.world_verts_cv(v_sl[side][k], E)
                    # Lambert 逐帧重算（法线随位姿变化）
                    scene.add(make_baked_mesh(verts_cv, hand_faces[side],
                                              rend.hand_rgba(verts_cv @ CV2GL.T)))
            for obj_id in anno["obj_list"]:
                verts_cv, faces = rend.obj_verts_cv(obj_id, fid, E)
                scene.add(make_baked_mesh(verts_cv, faces, bake[obj_id]))
            frame = rend.renderer.render(scene)[0]
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if snap and i in (0, N_FRAMES // 2, N_FRAMES - 1):
                vis_frames[i] = frame
        writer.release()
        cap = cv2.VideoCapture(out_path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n != N_FRAMES:
            os.remove(out_path)
            return "error", f"帧数 {n} != {N_FRAMES}，已删除待重试"
        if snap:
            vis_dir = os.path.join(out_root, "_vis", "{}_{}_{}".format(seq[:24], serial, clip))
            os.makedirs(vis_dir, exist_ok=True)
            for i, frame in vis_frames.items():
                fid = frame_ids[i]
                gt = cv2.imread(os.path.join(OAKINK2_DATA_ROOT, seq, serial, "{:06d}.png".format(fid)))
                gt = cv2.resize(gt, (frame.shape[1], frame.shape[0]))
                pair = np.concatenate([gt, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)], axis=1)  # 统一 BGR 拼接
                cv2.imwrite(os.path.join(vis_dir, "frame_{:02d}.png".format(i)), pair)
    finally:
        rend.close()
    return "ok", "{} 帧".format(N_FRAMES)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--units", nargs="*", default=None,
                   help="指定单位 seq/serial/clip；缺省按 oakink2_videos.txt 全量分片")
    p.add_argument("--only_val", action="store_true", help="只处理 val 段（后 2000 行）")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--clips_root", default=CLIPS_ROOT)
    p.add_argument("--output_root", default=OUT_ROOT_DEFAULT)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--snap", action="store_true", help="另写 _vis/ 左 GT 右渲染对照")
    args = p.parse_args()

    if args.units:
        units = [(0, u.split("/")[0], u.split("/")[1], int(u.split("/")[2]), False) for u in args.units]
    else:
        units = parse_units()
        if args.only_val:
            units = [u for u in units if u[4]]
        units.sort(key=lambda u: (not u[4], u[0]))
        units = [u for i, u in enumerate(units) if i % args.num_shards == args.shard_idx]
    if args.limit:
        units = units[:args.limit]
    print("[shard {}/{}] 待处理 {} 个单位".format(args.shard_idx, args.num_shards, len(units)))

    stats = {"ok": 0, "skip": 0, "error": 0}
    for unit in tqdm(units, desc="oakink2_mesh_color"):
        try:
            status, msg = process_unit(unit, args.clips_root, args.output_root, args.snap)
        except Exception as e:  # 单位异常不拖死分片
            status, msg = "error", repr(e)[:200]
        stats[status] += 1
        if status != "ok":
            print("  [{}] {}/{}/{}: {}".format(status, unit[1], unit[2], unit[3], msg))
    print("\n[shard {}] 完成: ok={} skip={} error={}".format(
        args.shard_idx, stats["ok"], stats["skip"], stats["error"]))


if __name__ == "__main__":
    main()
