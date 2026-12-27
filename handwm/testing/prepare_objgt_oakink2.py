"""Stage 0(一次性):OakInk2 物体 GT 预处理 —— 生成 1600 个评测样本的逐帧物体 GT 缓存。

被评物体口径(见 REPRODUCE.md §4):OakInk2 anno 无 grasp 标注、11 个
val 序列全多物体(2-14 个)→ 被评物体 = 帧0 手部有效 3D 关节(labels npz j3d_rh/lh)最近的
那个物体,即"被操作物体"代理,与 DexYCB 的 ycb_ids[ycb_grasp_ind] 语义对齐;无有效手时
退化为帧0 GT mask 面积最大者。(v1 曾用"全物体并集",gt 噪声底 IoU 仅 0.378 —— 并集框
提示下 SAM2 只锁单个物体,已弃用;调色板逐物体色可恢复单物体 mask。)

数据来源:
  mask  解码既有控制信号视频 data/oakink2_cond/processed_seg_mask/{seq}/{serial}/{clip}/
        output_seg.mp4(848x480x49,RGB:黑=bg、[61,230,250]=手、其余 CLASS_PROTOCAL[21:]
        调色板色=物体;mp4 抖动实测 ±5/通道 → 最近色量化;预检 25 个 val 物体无一撞黑/手色,
        物体色到手色最小距离 51.6、到黑 220.2)。本脚本用 ast 从 gen_hand_seg_oakink2.py
        原样解析调色板 literal,保证与生成侧逐位一致。
  3D   anno_preview/{seq}.pkl:gt_center3d[t] = mean_obj(顶点数加权) of
        (cam_extr[view][fid] @ obj_transf[obj][fid])[:3,:3] @ mesh_centroid + t;逐帧
        cam_intr -> K_eval(fx,cx x*720/848)。帧号 fid 来自 units.json:frame_ids(与
        labels npz 的 frame_id 字段一致性做首末帧断言)。
  mesh ckpts/eval_cache/object_repair/align_ds/{obj_id}/model.obj(object_repair.tar 解压)。

输出(每样本):{out_root}/{idx:04d}.npz,字段见 object_metric_common.load_objgt_oakink2;
mask 均已 resize 到 eval 720x480 空间(INTER_NEAREST)。断点续跑:已有 version 匹配的 npz 跳过。

交叉验证(--cross_check K):对 K 个单位用 mesh 顶点投影并集(848x480 原生空间,半径 2 圆盘
栅格化,与 gen_hand_seg_oakink2.transfer_2d_points_to_mask 同款)对照解码并集,抽样帧算 IoU。
预期 0.75-0.95(投影并集含被手遮挡像素,偏低是预期;阈值见 REPORT)。

CLI 示例:
  冒烟: python testing/prepare_objgt_oakink2.py --limit 16 --cross_check 4
  全量: 4 片并行 for i in 0..3: --shard_idx i --num_shards 4   (按 seq 粒度分片,pkl 只在本片加载)
  汇总: python testing/prepare_objgt_oakink2.py --aggregate    (合并 manifest_part_* -> manifest.json)

运行环境:PAM env(仅 numpy/cv2,无 torch/GPU 需求)。
"""
import argparse
import ast
import glob
import hashlib
import json
import os
import pickle
import sys
from functools import lru_cache

import cv2
import numpy as np
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from object_metric_common import (  # noqa: E402
    EVAL_W, EVAL_H, N_FRAMES, PROTOCOL, atomic_write_json, pack_masks,
    parse_obj_vertices, read_video_frames_cv2)

PAM_ROOT = os.path.join(current_dir, "..")
NATIVE_W, NATIVE_H = 848, 480
HAND_RGB = (61, 230, 250)
CACHE_VERSION = 4          # v4: 同场景调色板碰撞的连通域+投影重叠消歧;v3 修标签错位;v2 起被评物体=被操作物体

# ---------------- 调色板(与生成侧 gen_hand_seg_oakink2.py 完全一致) ----------------

def load_palette():
    """ast 解析 CLASS_PROTOCAL literal,返回 (pal_rgb (130,3) int32, n)。pal[0]=黑、pal[1]=手色。"""
    src_path = os.path.join(PAM_ROOT, "appearance_gen", "utils", "gen_hand_seg_oakink2.py")
    tree = ast.parse(open(src_path).read())
    cp = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "CLASS_PROTOCAL"
                                                for t in node.targets):
            cp = ast.literal_eval(node.value)
    if cp is None:
        raise RuntimeError("gen_hand_seg_oakink2.py 中找不到 CLASS_PROTOCAL")
    pal = np.asarray(cp[21:], dtype=np.int32)
    assert pal[0].tolist() == [0, 0, 0], f"palette[0] 应为背景黑,实际 {pal[0]}"
    assert pal[1].tolist() == list(HAND_RGB), f"palette[1] 应为手色,实际 {pal[1]}"
    return pal, len(pal)


class SegDecoder:
    """控制信号视频 -> 逐帧标签图(848x480)。最近色量化在"唯一色"上做,快且稳。

    object_labels: 标签值 = 调色板索引(0=背景, 1=手色, ≥2 的索引=对应调色板色的物体,
    供"被操作物体"选择);object_mask = 并集(labels>=2,交叉验证用)。
    """

    def __init__(self):
        pal, n = load_palette()
        self.pal_bgr = pal[:, ::-1].astype(np.int32)   # cv2 帧为 BGR
        self.n = n
        # 类级安全距:物体色(非 0/1)到手色/黑的最小距离(预检 51.6 / 220.2)
        d_hand = np.sqrt(((pal[2:] - np.array(HAND_RGB)) ** 2).sum(1)).min()
        d_black = np.sqrt((pal[2:] ** 2).sum(1)).min()
        assert min(d_hand, d_black) > 25, f"调色板类级色距过小: hand={d_hand:.1f} black={d_black:.1f}"

    def object_labels(self, frame_bgr):
        """单帧 (480,848,3) BGR uint8 -> 标签图 (480,848) uint8。"""
        h, w = frame_bgr.shape[:2]
        f = frame_bgr.reshape(-1, 3).astype(np.uint32)
        key = (f[:, 0] << 16) | (f[:, 1] << 8) | f[:, 2]
        uk, inv = np.unique(key, return_inverse=True)
        cols = np.stack([(uk >> 16) & 255, (uk >> 8) & 255, uk & 255], axis=1)
        pal = self.pal_bgr.astype(np.float32)
        d = ((cols.astype(np.float32)[:, None, :] - pal[None]) ** 2).sum(2)  # (U, n)
        cls = d.argmin(1).astype(np.uint8)   # 0=bg,1=hand,2..=物体(调色板索引+2)
        return cls[inv].reshape(h, w)

    def object_mask(self, frame_bgr):
        return self.object_labels(frame_bgr) >= 2


# ---------------- anno / mesh ----------------

class SeqAnno:
    """单序列 anno_preview pkl 的薄封装:逐帧 K、外参、物体位姿。"""

    def __init__(self, seq, anno_root, mesh_root):
        self.seq = seq
        with open(os.path.join(anno_root, f"{seq}.pkl"), "rb") as f:
            self.anno = pickle.load(f)
        self.obj_list = list(self.anno["obj_list"])
        self.cam_def = self.anno["cam_def"]
        self.cam_extr = self.anno["cam_extr"]
        self.cam_intr = self.anno["cam_intr"]
        self.centroids, self.n_verts, self.verts = {}, {}, {}
        for oid in self.obj_list:
            v = parse_obj_vertices(os.path.join(mesh_root, oid, "model.obj"))
            self.verts[oid] = v
            self.centroids[oid] = v.mean(axis=0)
            self.n_verts[oid] = len(v)
        # 调色板碰撞组:同场景内 md5%130 撞色的物体集合(如 C12001 与 O02@0039@00004
        # 同为索引 65)。碰撞组的逐物体 mask 需连通域+投影重叠消歧。
        by_pal = {}
        for oid in self.obj_list:
            by_pal.setdefault(palette_index(oid), []).append(oid)
        self.pal_groups = {k: v for k, v in by_pal.items() if len(v) > 1}

    def collision_group(self, oid):
        """与 oid 同色的物体组(含自身);无碰撞返回 None。"""
        return self.pal_groups.get(palette_index(oid))

    def view_of(self, serial):
        return self.cam_def[serial]

    def K_eval(self, view, fid):
        k = np.asarray(self.cam_intr[view][int(fid)], dtype=np.float64)
        sx = EVAL_W / NATIVE_W
        out = k.copy()
        out[0, 0] *= sx
        out[0, 2] *= sx
        return out

    def center3d_per_obj(self, view, fid):
        """逐物体 3D 中心(米,相机系);缺位姿物体记 None。"""
        e = np.asarray(self.cam_extr[view][int(fid)], dtype=np.float64)
        out = {}
        for oid in self.obj_list:
            tr = self.anno["obj_transf"].get(oid, {}).get(int(fid))
            if tr is None:
                out[oid] = None
                continue
            t = e @ np.asarray(tr, dtype=np.float64)
            out[oid] = t[:3, :3] @ self.centroids[oid] + t[:3, 3]
        return out

    def center3d(self, view, fid):
        """全物体顶点数加权 3D 中心(米,相机系)。"""
        cen, wts = [], []
        for oid, c in self.center3d_per_obj(view, fid).items():
            if c is not None:
                cen.append(c)
                wts.append(self.n_verts[oid])
        if not cen:
            return None
        return np.asarray(cen).T @ (np.asarray(wts) / np.sum(wts))


# ---------------- 单样本处理 ----------------

def unit_relpath(labels_line):
    """'data/oakink2_val_labels/{seq}/{serial}/{clip}' -> (seq, serial, clip)。"""
    parts = labels_line.rstrip("/").split("/")
    return parts[2], parts[3], parts[4]


def check_frame_alignment(labels_dir, fids):
    """帧对齐守卫(防 processed_seg_mask offby1):按文件名序遍历 labels npz,
    其内部 frame_id 序列应与 units.json frame_ids 完全一致。

    注意两种命名约定并存:多数序列按 anno 帧号命名(labels_003336.npz),部分序列按
    clip 内位置 0..48 顺序命名(labels_000001.npz)—— 守卫只看内部 frame_id 字段。
    """
    import glob as _glob
    files = sorted(_glob.glob(os.path.join(labels_dir, "labels_*.npz")))
    if len(files) != len(fids):
        raise ValueError(f"{labels_dir}: labels npz 数 {len(files)} != frame_ids 数 {len(fids)}")
    for t in (0, len(fids) // 2, len(fids) - 1):     # 首/中/末三点抽检
        fid = int(np.load(files[t])["frame_id"])
        if fid != int(fids[t]):
            raise ValueError(f"{labels_dir}: labels npz frame_id={fid} != units.json "
                             f"{fids[t]} (排序位 t={t})")


@lru_cache(maxsize=1024)
def palette_index(oid):
    """obj_id -> 调色板索引,复刻 gen_hand_seg_oakink2._load_object_id_json:
    优先 utils/object_id.json(本机不存在),否则 md5 哈希确定性分配(md5 % n)。"""
    import hashlib
    n = load_palette()[1]
    for p in (os.path.join(PAM_ROOT, "utils", "object_id.json"),
              os.path.join(PAM_ROOT, "appearance_gen", "utils", "object_id.json")):
        if os.path.exists(p):
            mapping = json.load(open(p))
            if "_resolver" not in mapping and oid in mapping:
                return int(mapping[oid])
    return int(hashlib.md5(oid.encode("utf-8")).hexdigest(), 16) % n


def disambiguate_color_mask(raw_mask, target_oid, group_oids, proj_masks):
    """同色碰撞消歧:raw = 该调色板色所有物体像素的并集;按 8 连通域与各物体
    mesh 投影的重叠像素数,把每个连通域归属到重叠最大的物体,返回 target 的部分。
    proj_masks: {oid: bool mask},与 raw 同分辨率(848x480)。"""
    if len(group_oids) < 2 or not raw_mask.any():
        return raw_mask
    num, cc = cv2.connectedComponents(raw_mask.astype(np.uint8), connectivity=8)
    out = np.zeros(raw_mask.shape, dtype=bool)
    for i in range(1, num):
        comp = cc == i
        best_oid, best_ov = None, -1
        for oid in group_oids:
            pm = proj_masks.get(oid)
            ov = int(np.logical_and(comp, pm).sum()) if pm is not None else 0
            if ov > best_ov:
                best_oid, best_ov = oid, ov
        if best_oid == target_oid:
            out |= comp
    return out


def hand_center_frame0(labels_dir):
    """帧0(排序位 0)有效手部 3D 关节均值(米,相机系);无有效手返回 None。

    j3d_rh/j3d_lh 为 (21,3) 相机系,valid_* 逐关节有效位(与 kpts 同源)。
    """
    files = sorted(glob.glob(os.path.join(labels_dir, "labels_*.npz")))
    if not files:
        return None
    d = np.load(files[0])
    pts = []
    for side in ("rh", "lh"):
        if f"j3d_{side}" not in d:
            continue
        j = d[f"j3d_{side}"]
        v = d[f"valid_{side}"].astype(bool) if f"valid_{side}" in d else np.ones(len(j), bool)
        if v.any():
            pts.append(j[v])
    if not pts:
        return None
    return np.concatenate(pts).mean(axis=0)


def choose_object(anno, view, fids, labels_dir, labels_frame0, mesh_root):
    """选"被操作物体":帧0 手部有效 3D 关节最近的物体(手抓着的即最近,与 DexYCB 的
    ycb_grasp_ind 语义对齐,3D 距离不受调色板碰撞污染);无有效手时退化为帧0 GT mask
    面积最大者(碰撞色先消歧)。返回 (obj_id, reason)。"""
    centers0 = anno.center3d_per_obj(view, fids[0])
    hc = hand_center_frame0(labels_dir)
    if hc is not None:
        cand = [(float(np.linalg.norm(c - hc)), oid)
                for oid, c in centers0.items() if c is not None]
        if cand:
            cand.sort()
            return cand[0][1], "nearest_to_hand_frame0"
    k0 = np.asarray(anno.cam_intr[view][int(fids[0])], dtype=np.float64)
    proj_cache = {}

    def area_of(oid):
        pal = palette_index(oid)
        raw = labels_frame0 == pal
        group = anno.pal_groups.get(pal)
        if not group or not raw.any():
            return int(raw.sum())
        for o in group:                      # 碰撞色:投影重叠消歧后再算面积
            if o not in proj_cache:
                proj_cache[o] = projected_mask(anno, view, fids[0], k0, mesh_root,
                                               [o], n_samples=10000)
        return int(disambiguate_color_mask(raw, oid, group, proj_cache).sum())

    areas = [(area_of(oid), oid) for oid in anno.obj_list]
    if not areas or max(areas)[0] == 0:
        return anno.obj_list[0], "fallback_first_all_occluded"
    return max(areas)[1], "largest_area_frame0"


def process_unit(idx, seq, serial, clip, seg_root, clips_root, labels_dir, anno, decoder,
                 out_root, mesh_root):
    seg_video = os.path.join(seg_root, seq, serial, clip, "output_seg.mp4")
    units_json = os.path.join(clips_root, seq, serial, clip, "units.json")
    fids = [int(f) for f in json.load(open(units_json))["frame_ids"]]
    assert len(fids) == N_FRAMES, f"{units_json}: frame_ids 长度 {len(fids)} != {N_FRAMES}"
    check_frame_alignment(labels_dir, fids)

    frames = read_video_frames_cv2(seg_video)          # (49,480,848,3) BGR
    assert frames.shape[0] == N_FRAMES and frames.shape[1:3] == (NATIVE_H, NATIVE_W), \
        f"{seg_video}: 形状 {frames.shape}"
    label_maps = [decoder.object_labels(f) for f in frames]

    view = anno.view_of(serial)
    if view not in anno.cam_extr or int(fids[0]) not in anno.cam_extr[view]:
        raise ValueError(f"idx={idx}: cam_extr 缺 {view}@{fids[0]}")
    obj_id, reason = choose_object(anno, view, fids, labels_dir, label_maps[0], mesh_root)
    pal_label = palette_index(obj_id)
    group = anno.pal_groups.get(pal_label)

    if group:
        # 碰撞色:逐帧投影重叠消歧(仅 1 个 val 序列 404 单位中的 73 个走到这里)
        masks_native = []
        for t, lm in enumerate(label_maps):
            raw = lm == pal_label
            if raw.any() and int(fids[t]) in anno.cam_extr[view]:
                k = np.asarray(anno.cam_intr[view][int(fids[t])], dtype=np.float64)
                proj = {o: projected_mask(anno, view, fids[t], k, mesh_root, [o],
                                          n_samples=10000) for o in group}
                raw = disambiguate_color_mask(raw, obj_id, group, proj)
            masks_native.append(raw)
        masks_native = np.stack(masks_native)
    else:
        masks_native = np.stack([lm == pal_label for lm in label_maps])
    masks_eval = np.stack([cv2.resize(m.astype(np.uint8), (EVAL_W, EVAL_H),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
                           for m in masks_native])
    gt_area = masks_eval.reshape(N_FRAMES, -1).sum(1).astype(np.int64)
    valid = gt_area > 0

    centers = np.full((N_FRAMES, 3), np.nan)
    k_eval = np.zeros((N_FRAMES, 3, 3))
    for t, fid in enumerate(fids):
        if view not in anno.cam_extr or int(fid) not in anno.cam_extr[view]:
            continue
        k_eval[t] = anno.K_eval(view, fid)
        c = anno.center3d_per_obj(view, fid).get(obj_id)
        if c is not None:
            centers[t] = c

    np.savez_compressed(
        os.path.join(out_root, f"{idx:04d}.npz"),
        masks_bit=pack_masks(masks_eval), mask_shape=np.asarray(masks_eval.shape, dtype=np.int64),
        gt_area=gt_area, valid=valid, gt_center3d=centers, K_eval=k_eval,
        frame_ids=np.asarray(fids, dtype=np.int64),
        obj_ids=np.array(json.dumps(anno.obj_list)), num_objects=len(anno.obj_list),
        obj_id_chosen=np.array(obj_id), obj_reason=np.array(reason),
        color_collided=np.array(bool(group)), version=CACHE_VERSION)
    return {"idx": idx, "seq": seq, "num_objects": len(anno.obj_list),
            "obj_id_chosen": obj_id, "obj_reason": reason,
            "color_collided": bool(group),
            "valid_frames": int(valid.sum()),
            "center3d_ok_frames": int(np.isfinite(centers).all(1).sum())}


# ---------------- 交叉验证:mesh 投影 vs 解码并集 ----------------

def disk_offsets(radius):
    """半径 r 圆盘 (dy,dx) 偏移表(与 gen_hand_seg_oakink2._disk_offsets 同语义)。"""
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    mask = (yy ** 2 + xx ** 2) <= radius ** 2
    return np.stack([yy[mask], xx[mask]], axis=1).astype(np.int64)   # (K,2) dy,dx


@lru_cache(maxsize=64)
def parse_obj_tris(path):
    """OBJ 的顶点 + 三角面(纯 numpy;'f a/b/c ...' 取顶点下标,1-based,负数相对)。"""
    verts, faces = [], []
    with open(path) as f:
        for ln in f:
            if ln.startswith("v "):
                p = ln.split()
                verts.append([float(p[1]), float(p[2]), float(p[3])])
            elif ln.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in ln.split()[1:]]
                for k in range(1, len(idx) - 1):        # 扇形三角化
                    faces.append([idx[0], idx[k], idx[k + 1]])
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(faces, dtype=np.int64)
    t[t > 0] -= 1
    t[t < 0] += len(v)
    return v, t


def sample_surface(path, n, seed=0):
    """面积加权三角形表面采样(等价 trimesh.sample.sample_surface,固定种子)。"""
    v, t = parse_obj_tris(path)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    keep = areas > 0
    a, b, c, areas = a[keep], b[keep], c[keep], areas[keep]
    rng = np.random.default_rng(seed)
    ti = rng.choice(len(a), size=n, p=areas / areas.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s, t2 = np.sqrt(r1), r1
    w0 = 1 - s
    w1 = s * (1 - r2)
    w2 = s * r2
    return a[ti] * w0[:, None] + b[ti] * w1[:, None] + c[ti] * w2[:, None]


def projected_mask(anno, view, fid, k_native, mesh_root, obj_ids, n_samples=25000):
    """物体表面采样投影 mask,半径 2 圆盘栅格化(与生成管线 load_object_data_mesh +
    transfer_2d_points_to_mask(radius=2) 同款,848x480)。obj_ids 为列表时取并集。"""
    e = np.asarray(anno.cam_extr[view][int(fid)], dtype=np.float64)
    m = np.zeros((NATIVE_H, NATIVE_W), dtype=bool)
    off = disk_offsets(2)
    for oid in obj_ids:
        tr = anno.anno["obj_transf"].get(oid, {}).get(int(fid))
        if tr is None:
            continue
        pts = sample_surface(os.path.join(mesh_root, oid, "model.obj"), n_samples)
        t = e @ np.asarray(tr, dtype=np.float64)
        vc = pts @ t[:3, :3].T + t[:3, 3]
        z = vc[:, 2]
        ok = z > 1e-6
        u = vc[ok, 0] / z[ok] * k_native[0, 0] + k_native[0, 2]
        w_ = vc[ok, 1] / z[ok] * k_native[1, 1] + k_native[1, 2]
        ui = np.round(u).astype(np.int64)
        vi = np.round(w_).astype(np.int64)
        inb = (ui >= 0) & (ui < NATIVE_W) & (vi >= 0) & (vi < NATIVE_H)
        ui, vi = ui[inb], vi[inb]
        px = (ui[:, None] + off[None, :, 1]).ravel()   # 列 1 = dx
        py = (vi[:, None] + off[None, :, 0]).ravel()   # 列 0 = dy
        ok2 = (px >= 0) & (px < NATIVE_W) & (py >= 0) & (py < NATIVE_H)
        m[py[ok2], px[ok2]] = True
    return m


def cross_check_unit(idx, seq, serial, clip, seg_root, anno, decoder, mesh_root,
                     labels_dir, n_frames=4):
    """被选物体的 mesh 投影 mask vs 控制信号解码 mask 的 IoU(抽样帧)。"""
    seg_video = os.path.join(seg_root, seq, serial, clip, "output_seg.mp4")
    frames = read_video_frames_cv2(seg_video)
    units_json = os.path.join("data", "oakink2_clips", seq, serial, clip, "units.json")
    fids = [int(f) for f in json.load(open(units_json))["frame_ids"]]
    view = anno.view_of(serial)
    obj_id, _reason = choose_object(anno, view, fids, labels_dir,
                                    decoder.object_labels(frames[0]), mesh_root)
    pal_label = palette_index(obj_id)
    group = anno.pal_groups.get(pal_label)
    ts = np.linspace(0, N_FRAMES - 1, min(n_frames, N_FRAMES)).astype(int)
    ious, contains = [], []
    for t in ts:
        fid = fids[t]
        if view not in anno.cam_extr or int(fid) not in anno.cam_extr[view]:
            continue
        k_native = np.asarray(anno.cam_intr[view][fid], dtype=np.float64)
        proj = projected_mask(anno, view, fid, k_native, mesh_root, [obj_id])
        dec = decoder.object_labels(frames[t]) == pal_label
        if group and dec.any():
            proj_g = {o: (proj if o == obj_id else
                          projected_mask(anno, view, fid, k_native, mesh_root, [o],
                                         n_samples=10000)) for o in group}
            dec = disambiguate_color_mask(dec, obj_id, group, proj_g)
        inter = np.logical_and(proj, dec).sum()
        union = np.logical_or(proj, dec).sum()
        if union > 0:
            ious.append(float(inter) / float(union))
        if dec.any():
            contains.append(float(inter / dec.sum()))    # dec-in-proj 包含率(遮挡判据)
    return {"idx": idx, "obj_id": obj_id, "ious": ious,
            "mean_iou": float(np.mean(ious)) if ious else None,
            "mean_contain": float(np.mean(contains)) if contains else None}


# ---------------- 主流程 ----------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--filelist", default="data/oakink2_val_filelist/labels.txt")
    ap.add_argument("--videos_file", default="data/oakink2_val_filelist/videos.txt")
    ap.add_argument("--seg_root", default="data/oakink2_cond/processed_seg_mask")
    ap.add_argument("--clips_root", default="data/oakink2_clips")
    ap.add_argument("--anno_root", default="data/OakInk-v2/anno_preview")
    ap.add_argument("--mesh_root", default="ckpts/eval_cache/object_repair/object_repair/align_ds")
    ap.add_argument("--out_root", default="ckpts/eval_cache/object_gt/oakink2")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="仅处理前 N 个单位(冒烟)")
    ap.add_argument("--cross_check", type=int, default=0, help="交叉验证单位数")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--aggregate", action="store_true", help="合并 manifest_part_* -> manifest.json")
    args = ap.parse_args()

    if args.aggregate:
        merge_manifests(args)
        return

    os.makedirs(args.out_root, exist_ok=True)
    lines = [ln for ln in open(args.filelist).read().splitlines() if ln.strip()]
    units = []                      # (idx, seq, serial, clip, labels_dir)
    for idx, ln in enumerate(lines):
        seq, serial, clip = unit_relpath(ln)
        units.append((idx, seq, serial, clip, ln))
    if args.limit:
        units = units[:args.limit]

    seqs = sorted({u[1] for u in units})
    my_seqs = [s for i, s in enumerate(seqs) if i % args.num_shards == args.shard_idx]
    my_units = [u for u in units if u[1] in set(my_seqs)]
    print(f"[shard {args.shard_idx}/{args.num_shards}] seqs={len(my_seqs)}/{len(seqs)} "
          f"units={len(my_units)}/{len(units)}", flush=True)

    decoder = SegDecoder()
    stats, xchecks, errors = [], [], []
    for seq in my_seqs:
        anno = SeqAnno(seq, args.anno_root, args.mesh_root)
        seq_units = [u for u in my_units if u[1] == seq]
        for idx, s, serial, clip, labels_dir in tqdm(seq_units, desc=seq[-16:]):
            out_npz = os.path.join(args.out_root, f"{idx:04d}.npz")
            if os.path.exists(out_npz) and not args.overwrite:
                try:
                    if int(np.load(out_npz)["version"]) == CACHE_VERSION:
                        continue
                except Exception:
                    pass
            try:
                stats.append(process_unit(idx, s, serial, clip, args.seg_root,
                                          args.clips_root, labels_dir, anno, decoder,
                                          args.out_root, args.mesh_root))
            except Exception as exc:                    # noqa: BLE001 单样本失败不拖垮全片
                errors.append({"idx": idx, "error": f"{type(exc).__name__}: {exc}"})
                print(f"[error] idx={idx}: {exc}", flush=True)
        if args.cross_check:
            picks = [u for u in seq_units][::max(1, len(seq_units) // args.cross_check)][:args.cross_check]
            for u in picks:
                try:
                    xchecks.append(cross_check_unit(u[0], u[1], u[2], u[3], args.seg_root,
                                                    anno, decoder, args.mesh_root, u[4]))
                except Exception as exc:                # noqa: BLE001
                    xchecks.append({"idx": u[0], "error": str(exc)})
        del anno

    part = os.path.join(args.out_root, f"manifest_part_{args.shard_idx}.json")
    from collections import Counter
    reasons = Counter(s["obj_reason"] for s in stats)
    chosen = Counter(s["obj_id_chosen"] for s in stats)
    atomic_write_json(part, {
        "shard_idx": args.shard_idx, "num_shards": args.num_shards,
        "num_units": len(my_units), "num_written": len(stats), "errors": errors,
        "valid_frame_ratio": (float(np.mean([s["valid_frames"] for s in stats])) if stats else None),
        "center3d_ok_ratio": (float(np.mean([s["center3d_ok_frames"] for s in stats])) if stats else None),
        "choose_reasons": dict(reasons), "chosen_top": chosen.most_common(8),
        "num_color_collided": sum(1 for s in stats if s.get("color_collided")),
        "cross_check": xchecks, "palette_md5": hashlib.md5(
            json.dumps(load_palette()[0].tolist()).encode()).hexdigest()[:12],
        "protocol_version": PROTOCOL["version"], "cache_version": CACHE_VERSION})
    print(f"[shard {args.shard_idx}] 完成: {len(stats)} 写出, {len(errors)} 错误 -> {part}", flush=True)


def merge_manifests(args):
    parts = sorted(glob.glob(os.path.join(args.out_root, "manifest_part_*.json")))
    merged = {"parts": [], "num_units": 0, "num_written": 0, "errors": [],
              "cross_check": [], "num_npz": len(glob.glob(os.path.join(args.out_root, "????.npz")))}
    for p in parts:
        d = json.load(open(p))
        merged["parts"].append(p)
        merged["num_units"] += d["num_units"]
        merged["num_written"] += d["num_written"]
        merged["errors"] += d["errors"]
        merged["cross_check"] += d["cross_check"]
        merged.update({k: d[k] for k in ("palette_md5", "protocol_version", "cache_version")
                       if k in d})
    ious = [c["mean_iou"] for c in merged["cross_check"] if c.get("mean_iou") is not None]
    merged["cross_check_mean_iou"] = float(np.mean(ious)) if ious else None
    merged["cross_check_min_iou"] = float(np.min(ious)) if ious else None
    atomic_write_json(os.path.join(args.out_root, "manifest.json"), merged)
    print(json.dumps({k: v for k, v in merged.items() if k != "parts" and k != "cross_check"},
                     ensure_ascii=False, indent=1))
    if merged["errors"]:
        print(f"[warn] {len(merged['errors'])} 个单位失败,详见 manifest.json")


if __name__ == "__main__":
    main()
