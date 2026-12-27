"""物体指标公共工具:PAM / hamer3 双 env 共用,仅依赖 numpy/cv2/yaml + 标准库。

三个评测脚本的共享层:
  - Stage 0  testing/prepare_objgt_oakink2.py   (PAM env, OakInk2 物体 GT 缓存)
  - Stage 1  testing/evaluate_object_sam2.py    (hamer3 env, SAM2 分割 -> 2D 指标)
  - Stage 2  testing/evaluate_object_3d.py      (PAM env, ZoeDepth 反投影 -> 3D 指标)

指标口径(三个脚本必须一致,变更需 bump PROTOCOL["version"]):
  被评物体   DexYCB  = 被抓单体 ycb_ids[ycb_grasp_ind](meta.yml 逐 session 读,非恒 0)
             OakInk2 = obj_list 全物体并集(=控制信号 seg 视频的"物体区域",无 grasp 标注)
  eval 空间  720x480;x 方向纯拉伸:DexYCB 原生 640x480 -> x*720/640,OakInk2 848x480 -> x*720/848
  帧对齐     DexYCB 原视频 N 帧 -> frame_indices = list(range(0, N, N//49))[:49];两数据集
             评测视频(gen/gt_XXXX.mp4)均恒 49 帧,帧 0 = I2V 条件帧(=GT 帧,frame0 字段作 sanity)
  有效帧     valid_gt 帧 = GT mask 面积 > 0(物体可见;被手完全遮挡帧剔除)
             center2d 帧 = valid_gt 且 est mask 非空
             center3d 帧 = GT 面积 >= MIN_GT_AREA_PX 且 est 面积 >= MIN_EST_AREA3D_PX
             est 空(valid_gt 下)= miss:该帧 IoU 计 0,center2d/3d 剔除,miss_rate 单列
  估计协议   SAM2.1 hiera_large,仅帧 0 一次 GT mask 外接框 box prompt,视频传播,不中途再提示

坐标/单位:GT mask 与 est mask 都在 eval 720x480 空间;gt_center3d 单位米(相机系);
           center3d 误差单位 mm;center2d 误差单位 px。
"""
import glob
import json
import os
import re
from functools import lru_cache

import cv2
import numpy as np
import yaml

# ---------------- 常量与协议指纹 ----------------

EVAL_W, EVAL_H, N_FRAMES = 720, 480, 49
DEX_YCB_DIR = os.environ.get("DEX_YCB_DIR", "data/dexycb")
OAKINK2_ANNO_DIR = os.environ.get(
    "OAKINK2_ANNO_DIR", "data/OakInk-v2/anno_preview")

MIN_GT_AREA_PX = 100     # center3d 的 GT mask 最小面积(eval 空间 px)
MIN_EST_AREA3D_PX = 50   # center3d 的 est mask 最小面积(eval 空间 px)

# DexYCB 官方 ycb_id -> 模型目录(toolkit _YCB_CLASSES,同 appearance_gen/utils/dexycb_edge_vis_v2.py)
YCB_CLASSES = {
    1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
    4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
    7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
    10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
    13: "024_bowl", 14: "025_mug", 15: "035_power_drill", 16: "036_wood_block",
    17: "037_scissors", 18: "040_large_marker", 19: "051_large_clamp",
    20: "052_extra_large_clamp", 21: "061_foam_brick",
}

PROTOCOL = {
    "version": "20261109",
    "sam2": "sam2.1_hiera_large",
    "sam2_prompt": "frame0 GT-mask bbox (xyxy, no margin), single prompt, no re-prompt",
    "depth": "Intel/zoedepth-nyu-kitti (ZoeDepthImageProcessor 口径: 0.5-norm, 384x576 保AR "
             "resize, per-frame batch=1; per-clip 尺度用条件帧 GT 物体深度标定)",
    "min_gt_area_px": MIN_GT_AREA_PX,
    "min_est_area3d_px": MIN_EST_AREA3D_PX,
    "dexycb_object": "ycb_ids[ycb_grasp_ind]",
    "oakink2_object": "frame0 手部有效 3D 关节最近的物体(被操作物代理;无有效手时取帧0 "
                      "面积最大者);mask 解码自 processed_seg_mask 控制信号视频(逐物体调色板色)",
    "frame_alignment": "range(0,N,N//49)[:49]; eval videos are 49-frame 720x480; frame0=I2V condition",
}


# ---------------- 通用小工具 ----------------

def collect_indices(eval_dir):
    """generated 与 gt 的交集索引(升序),与 evaluate_metrics_dexycb_hand.py 同规则。"""
    def idxs(pattern):
        out = set()
        for p in glob.glob(pattern):
            m = re.search(r"(\d{4})\.mp4$", p)
            if m:
                out.add(int(m.group(1)))
        return out
    gen = idxs(os.path.join(eval_dir, "generated", "generated_*.mp4"))
    gt = idxs(os.path.join(eval_dir, "gt", "gt_*.mp4"))
    return sorted(gen & gt)


def load_lines(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def read_video_frames_cv2(path):
    """cv2 读视频为 (T,H,W,3) uint8 BGR(hamer3 无 decord,PAM env 也统一用 cv2)。"""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"{path}: 读不到任何帧")
    return np.stack(frames)


def video_frame_count_cv2(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def atomic_write_json(path, obj):
    """原子写 JSON(.tmp + os.replace),与 metrics_hand v2 同模式。"""
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def mask_stats(mask):
    """bool mask -> (area, cx, cy);空 mask 返回 (0, nan, nan)。质心为像素坐标 (x, y)。"""
    area = int(mask.sum())
    if area == 0:
        return 0, float("nan"), float("nan")
    ys, xs = np.nonzero(mask)
    return area, float(xs.mean()), float(ys.mean())


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union > 0 else float("nan")


def pack_masks(masks):
    """(T,H,W) bool -> (T, ceil(HW/8)) uint8(np.packbits 平铺)。"""
    t, h, w = masks.shape
    return np.packbits(masks.reshape(t, -1), axis=1)


def unpack_masks(bits, shape):
    """pack_masks 的逆;shape=(T,H,W)。"""
    t = shape[0]
    flat = np.unpackbits(bits, axis=1, count=shape[1] * shape[2])
    return flat.reshape(shape).astype(bool)


# ---------------- DexYCB GT ----------------

def dexycb_frame_indices(video_path):
    """原视频帧采样,复刻 training/dataset.py。"""
    n = video_frame_count_cv2(video_path)
    return list(range(0, n, n // N_FRAMES))[:N_FRAMES]


@lru_cache(maxsize=4096)
def dexycb_meta(labels_dir):
    """labels.txt 行(形如 data/dexycb/{subj}/{sess}/{cam})对应 session 的 meta.yml。"""
    parts = labels_dir.rstrip("/").split("/")
    session_dir = os.path.join(*parts[:-1])
    with open(os.path.join(session_dir, "meta.yml")) as f:
        return yaml.safe_load(f)


def dexycb_grasp_ycb_id(labels_dir):
    """被抓物体的 ycb_id。ycb_grasp_ind 非恒 0(全量分布 0:274/1:254/2:265/3:137/4:70)。"""
    meta = dexycb_meta(labels_dir)
    return int(meta["ycb_ids"][int(meta["ycb_grasp_ind"])])


def dexycb_gt_mask_eval(labels_dir, frame_idx, ycb_id):
    """单帧 GT 物体 mask(480x640 原生 seg==ycb_id -> INTER_NEAREST resize 到 720x480)。"""
    label = np.load(os.path.join(labels_dir, f"labels_{frame_idx:06d}.npz"))
    seg = label["seg"]                      # (480,640) uint8: 0=bg, 255=hand, 其余=YCB id
    mask = (seg == ycb_id).astype(np.uint8)
    return cv2.resize(mask, (EVAL_W, EVAL_H), interpolation=cv2.INTER_NEAREST).astype(bool)


@lru_cache(maxsize=64)
def parse_obj_vertices(path):
    """纯 numpy 解析 OBJ 的 'v x y z' 行(米制);PAM env 无 trimesh。"""
    verts = []
    with open(path) as f:
        for ln in f:
            if ln.startswith("v "):
                parts = ln.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not verts:
        raise ValueError(f"{path}: 无顶点")
    return np.asarray(verts, dtype=np.float64)


@lru_cache(maxsize=64)
def ycb_mesh_centroid(ycb_id):
    """YCB 物体 mesh 顶点均值(米,模型系),与 pose_y 的 [R|t] 配合得相机系 GT 中心。"""
    p = os.path.join(DEX_YCB_DIR, "models", YCB_CLASSES[int(ycb_id)], "textured_simple.obj")
    return parse_obj_vertices(p).mean(axis=0)


@lru_cache(maxsize=4096)
def dexycb_K_eval(serial):
    """eval 720x480 空间内参 dict(fx,cx x*720/640;fy,cy 不变)。

    原生内参加载自 DEX_YCB_DIR/calibration/intrinsics/{serial}_640x480.yml(color 节)。
    """
    p = os.path.join(DEX_YCB_DIR, "calibration", "intrinsics", f"{serial}_640x480.yml")
    intr = yaml.load(open(p), Loader=yaml.FullLoader)["color"]
    sx = EVAL_W / 640.0
    return {"fx": float(intr["fx"]) * sx, "fy": float(intr["fy"]),
            "cx": float(intr["ppx"]) * sx, "cy": float(intr["ppy"])}


def dexycb_gt_center3d(labels_dir, frame_idx, ycb_id):
    """单帧 GT 物体 3D 中心(米,相机系):pose_y([R|t]) 作用于 mesh 顶点均值。"""
    label = np.load(os.path.join(labels_dir, f"labels_{frame_idx:06d}.npz"))
    meta = dexycb_meta(labels_dir)
    obj_i = list(meta["ycb_ids"]).index(int(ycb_id))
    pose = label["pose_y"][obj_i]           # (3,4) 物体->相机
    return pose[:3, :3] @ ycb_mesh_centroid(int(ycb_id)) + pose[:3, 3]


# ---------------- OakInk2 物体 GT 缓存读取 ----------------

def load_objgt_oakink2(idx, objgt_root):
    """读 Stage 0 缓存 ckpts/eval_cache/object_gt/oakink2/{idx:04d}.npz(v2:被操作物体)。

    返回 dict:masks(bool (49,480,720),eval 空间,被选物体的 mask)、gt_area(int (49,))、
    valid(bool (49,))、gt_center3d((49,3) 米,相机系,被选物体)、K_eval((49,3,3),fx/cx 已
    x*720/848)、frame_ids、obj_ids(全物体列表)、obj_id_chosen、obj_reason。
    """
    p = os.path.join(objgt_root, f"{idx:04d}.npz")
    d = np.load(p, allow_pickle=False)
    shape = tuple(int(v) for v in d["mask_shape"])
    return {
        "masks": unpack_masks(d["masks_bit"], shape),
        "gt_area": d["gt_area"],
        "valid": d["valid"],
        "gt_center3d": d["gt_center3d"],
        "K_eval": d["K_eval"],
        "frame_ids": d["frame_ids"],
        "obj_ids": json.loads(str(d["obj_ids"])),
        "obj_id_chosen": str(d["obj_id_chosen"]) if "obj_id_chosen" in d else None,
        "obj_reason": str(d["obj_reason"]) if "obj_reason" in d else None,
    }


# ---------------- 指标计算(Stage 1/2 共用语义) ----------------

def center2d_frames(gt_masks, est_masks):
    """逐帧 2D 指标原料。返回 dict of lists(长度 T,None=该帧不适用):
    iou(gt 有效帧;est 空 -> 0.0)、center2d_px(双非空帧)、miss(bool,gt 有效而 est 空)、
    gt_area、est_area、gt_cxdy、est_cxdy。
    """
    t = gt_masks.shape[0]
    iou, c2d, miss = [], [], []
    gt_area, est_area, gt_c, est_c = [], [], [], []
    for i in range(t):
        ga, gx, gy = mask_stats(gt_masks[i])
        ea, ex, ey = mask_stats(est_masks[i])
        gt_area.append(int(ga)); est_area.append(int(ea))
        gt_c.append([gx, gy]); est_c.append([ex, ey])
        if ga == 0:                      # GT 不可见帧:全部不适用
            iou.append(None); c2d.append(None); miss.append(None)
            continue
        miss.append(ea == 0)
        iou.append(0.0 if ea == 0 else mask_iou(est_masks[i], gt_masks[i]))
        c2d.append(None if ea == 0 else float(np.hypot(ex - gx, ey - gy)))
    return {"iou": iou, "center2d_px": c2d, "miss": miss,
            "gt_area": gt_area, "est_area": est_area, "gt_c": gt_c, "est_c": est_c}


def mean_of(vals):
    xs = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return float(np.mean(xs)) if xs else None
