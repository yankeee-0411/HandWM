"""批量生成「手+物体 mesh 彩色渲染」视频（DexYCB，黑底，PAM 条件/GT）。

复用 dexycb_edge_vis_v2.py 的 EdgeRenderer（EGL offscreen / MANO FK / 物体位姿），
场景组装在本脚本内: ambient=(1,1,1) 且零光源 = 无光照渲染（物体颜色精确复现
首帧，见 pyrender mesh.frag L422 的 ambient 加法项），Lambert 折进手的顶点色。

颜色来源（每 key 烘焙一次）:
  物体: 该 key 首帧 RGB 投影烘焙顶点色。采样经 depth 自遮挡 + GT seg 双重
      门控（被手/邻物遮挡的像素不采），不可见顶点按物体本体系 cKDTree 4-NN
      反距离加权扩散（随刚体转动，转面后无破洞；背面为外推色，单帧烘焙的
      固有极限）。
  手:   固定常数 Lambert（纯法线函数，无逐帧归一化，帧间亮度稳定）x 肤色。
注意 pyrender mesh.frag L446 输出做 pow(1/2.2) 而顶点色不做 sRGB->linear，
顶点色须预 ^GAMMA 抵消，否则整体偏亮 ~+60。

输出: data/dexycb_mesh_color/{key}/mesh_color.mp4  （fps=15, 640x480，帧数与
data/dexycb_videos/{key}/video.mp4 对齐；--snap 时另写 _vis/ 快照与 frame-0
物体 mask MAE，期望 10~13，>40 说明 gamma/投影方向错）
幂等: 输出已存在且帧数对齐则 skip；写完重读帧数不符则删除报 error
（cv2.VideoWriter 会静默丢帧）。
分片: --num_shards N --shard_idx i 取模分片（EGL_DEVICE_ID 由 runner 轮询设置）。

运行（hamer3 环境，照 run_mesh_color_dexycb.sh）:
  EGL_DEVICE_ID=5 python \
      appearance_gen/utils/dexycb_mesh_color_gen.py \
      --keys 20200709-subject-01/20200709_142123/836212060125 --snap
"""
import argparse
import glob
import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pyrender
import trimesh
from scipy.spatial import cKDTree
from tqdm import tqdm

from dexycb_edge_vis_v2 import CV2GL, FPS, H, W, EdgeRenderer

OUT_NAME = "mesh_color.mp4"
SKIN_RGB = np.array([250, 200, 180], np.float64)    # 手肤色 (RGB, 0-255)
HAND_LIGHT = np.array([0.4, 0.8, 0.6], np.float64)  # GL 系方向光，固定常数
GAMMA = 2.2      # 抵消 pyrender 输出 pow(1/2.2)
BAKE_EPS = 0.02  # 烘焙可见性深度容差(米)
FILL_K = 4       # 不可见顶点兜底的近邻数


def make_baked_mesh(verts_cv, faces, rgba):
    """顶点色 mesh（GL 系）。注意: ColorVisuals 的第二位置参数是 face_colors，
    必须关键字传 vertex_colors；不传 material（否则 COLOR_0 被静默丢弃），
    渲染端把内部材质的 alphaMode 从 BLEND 改回 OPAQUE。"""
    tm = trimesh.Trimesh(verts_cv @ CV2GL.T, faces, process=False)
    tm.visual = trimesh.visual.ColorVisuals(tm, vertex_colors=rgba)
    mesh = pyrender.Mesh.from_trimesh(tm, smooth=True)
    for prim in mesh.primitives:
        prim.material.alphaMode = "OPAQUE"
    return mesh


def render_depth(rend, verts_cv, faces):
    """单物体白模 depth（线性米，背景 0），烘焙可见性用。"""
    tm = trimesh.Trimesh(verts_cv @ CV2GL.T, faces, process=False)
    mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[1.0, 1.0, 1.0, 1.0], metallicFactor=0.0, roughnessFactor=1.0)
    scene = pyrender.Scene(bg_color=[0, 0, 0, 1.0], ambient_light=np.ones(3))
    scene.add(rend.camera, pose=np.eye(4))
    scene.add(pyrender.Mesh.from_trimesh(tm, material=mat))
    return rend.renderer.render(scene)[1]


def _bilinear_sample(img, u, v):
    """img (H,W,3) float64，u=列 v=行，双线性采样。"""
    u = np.clip(u, 0, W - 1)
    v = np.clip(v, 0, H - 1)
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    u1 = np.minimum(u0 + 1, W - 1)
    v1 = np.minimum(v0 + 1, H - 1)
    du = (u - u0)[:, None]
    dv = (v - v0)[:, None]
    return (img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u1] * du * (1 - dv)
            + img[v1, u0] * (1 - du) * dv + img[v1, u1] * du * dv)


def _fill_invisible(verts_local, ok, colors):
    """不可见顶点取本体系 k-NN 反距离加权色（k-1 时距离为 0，clip 防除零）。"""
    if ok.all():
        return colors
    if not ok.any():
        return np.full_like(colors, colors.mean(axis=0))
    k = min(FILL_K, int(ok.sum()))
    d, idx = cKDTree(verts_local[ok]).query(verts_local[~ok], k=k)
    if k == 1:  # scipy 的 query 在 k=1 时返回一维数组
        d = d[:, None]
        idx = idx[:, None]
    w = 1.0 / np.maximum(d, 1e-6)
    colors[~ok] = (colors[ok][idx] * w[..., None]).sum(axis=1) / w.sum(axis=1, keepdims=True)
    return colors


def bake_object(rend, rgb, seg, yid, pose_y, mesh):
    """单物体顶点色烘焙。返回 (V,4) uint8（RGB 已预 gamma）。"""
    K = np.array([[rend.intr["fx"], 0, rend.intr["ppx"]],
                  [0, rend.intr["fy"], rend.intr["ppy"]],
                  [0, 0, 1.0]])
    verts_local = np.asarray(mesh.vertices)
    verts_cv = rend.obj_verts(mesh, pose_y)

    depth = render_depth(rend, verts_cv, np.asarray(mesh.faces))
    P = verts_cv @ K.T
    z = P[:, 2]
    uv = P[:, :2] / z[:, None]
    iu = np.round(uv[:, 0]).astype(int)
    iv = np.round(uv[:, 1]).astype(int)
    inb = (z > 0) & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)

    ok = np.zeros(len(verts_local), bool)
    ok[inb] = ((depth[iv[inb], iu[inb]] > 0)
               & (z[inb] <= depth[iv[inb], iu[inb]] + BAKE_EPS)
               & (seg[iv[inb], iu[inb]] == yid))  # 被手/邻物遮挡的像素不采
    colors = _bilinear_sample(rgb.astype(np.float64), uv[:, 0], uv[:, 1])
    colors = _fill_invisible(verts_local, ok, colors)

    lin = np.clip(colors / 255.0, 0, 1) ** GAMMA
    return np.concatenate([(lin * 255).astype(np.uint8),
                           np.full((len(verts_local), 1), 255, np.uint8)], axis=1)


def bake_key_colors(rend, n):
    """首帧 RGB 烘焙各物体顶点色。返回 {obj_idx: (V,4) uint8}。"""
    fi = 0  # 实测 frame0 位姿必有效（46k 帧无全零哨兵），此循环纯防御
    while fi < n:
        lab = np.load(os.path.join(rend.label_dir, "labels_{:06d}.npz".format(fi)))
        if all(np.abs(lab["pose_y"][j]).max() > 0
               for j in range(len(rend.obj_meshes))):
            break
        fi += 1
    rgb = cv2.cvtColor(cv2.imread(os.path.join(rend.label_dir,
                                               "color_{:06d}.jpg".format(fi))),
                       cv2.COLOR_BGR2RGB)
    return {j: bake_object(rend, rgb, lab["seg"], rend.ycb_ids[j],
                           lab["pose_y"][j].reshape(3, 4), mesh)
            for j, mesh in enumerate(rend.obj_meshes)}


def hand_rgba(rend, pose_m):
    """肤色 x 固定常数 Lambert（法线在 GL 系取，翻转后才是外向）。"""
    verts = rend.mano_verts(pose_m) @ CV2GL.T
    n = trimesh.Trimesh(verts, rend.mano.faces, process=False).vertex_normals
    l = HAND_LIGHT / np.linalg.norm(HAND_LIGHT)
    sh = np.clip(0.45 + 0.35 * np.maximum(n @ l, 0) + 0.30 * n[:, 2], 0, 1)
    lin = (SKIN_RGB[None, :] / 255.0 * sh[:, None]) ** GAMMA
    return np.concatenate([(lin * 255).astype(np.uint8),
                           np.full((len(verts), 1), 255, np.uint8)], axis=1)


def build_scene(rend, meshes):
    """无光照黑底场景: ambient=(1,1,1) 且零光源，颜色即 albedo。"""
    scene = pyrender.Scene(bg_color=[0, 0, 0, 1.0], ambient_light=np.ones(3))
    scene.add(rend.camera, pose=np.eye(4))
    for mesh in meshes:
        scene.add(mesh)
    return scene


def render_frame(rend, bake, label):
    meshes = []
    pose_m = label["pose_m"][0]
    if np.abs(pose_m).max() > 0:
        meshes.append(make_baked_mesh(rend.mano_verts(pose_m), rend.mano.faces,
                                      hand_rgba(rend, pose_m)))
    for j, mesh in enumerate(rend.obj_meshes):
        py = label["pose_y"][j]
        if py.ndim == 3:
            py = py.reshape(3, 4)
        if np.abs(py).max() > 0:
            rgba = bake.get(j)
            if rgba is None:
                rgba = np.full((len(mesh.vertices), 4), 128, np.uint8)
            meshes.append(make_baked_mesh(rend.obj_verts(mesh, py),
                                          np.asarray(mesh.faces), rgba))
    return rend.renderer.render(build_scene(rend, meshes))[0]


def video_frame_count(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else None
    cap.release()
    return n if n and n > 0 else None


def snapshot(rend, bake, key, n, output_root):
    """快照帧 {0, n//2, n-1}: 左 GT | 右渲染；frame0 打印物体 mask MAE。"""
    vis_dir = os.path.join(output_root, "_vis", key.replace("/", "_"))
    os.makedirs(vis_dir, exist_ok=True)
    for i in (0, n // 2, n - 1):
        label = np.load(os.path.join(rend.label_dir, "labels_{:06d}.npz".format(i)))
        frame = render_frame(rend, bake, label)
        gt = cv2.cvtColor(cv2.imread(os.path.join(rend.label_dir,
                                                  "color_{:06d}.jpg".format(i))),
                          cv2.COLOR_BGR2RGB)
        pair = np.concatenate([gt, frame], axis=1)
        cv2.imwrite(os.path.join(vis_dir, "frame_{:03d}.png".format(i)),
                    cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
        if i == 0:
            mask = np.isin(label["seg"], rend.ycb_ids)
            mae = np.abs(frame.astype(np.float64) - gt.astype(np.float64))[mask].mean()
            print("  [snap] frame0 物体mask MAE={:.1f}（期望 10~13，>40 为异常）".format(mae))


def process_one(key, video_root, output_root, snap=False):
    """渲染一个 key 的 mesh_color.mp4。返回 (key, status, msg)。"""
    out_path = os.path.join(output_root, key, OUT_NAME)
    video_path = os.path.join(video_root, key, "video.mp4")
    if not os.path.exists(video_path):
        return key, "error", "缺少 {}".format(video_path)
    n_v = video_frame_count(video_path)
    if not n_v:
        return key, "error", "video.mp4 不可读"
    # 幂等：帧数与 video.mp4 对齐才算已完成
    if os.path.exists(out_path):
        n_o = video_frame_count(out_path)
        if n_o == n_v:
            return key, "skip", "已存在且帧数对齐({})".format(n_o)

    rend = EdgeRenderer(key)
    try:
        label_files = sorted(f for f in os.listdir(rend.label_dir)
                             if f.startswith("labels_") and f.endswith(".npz"))
        n = min(n_v, len(label_files))
        if n < 49:
            print("  [warn] {} 帧数 {} < 49（frame bucket 对齐底线）".format(key, n))

        bake = bake_key_colors(rend, n)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                 FPS, (W, H))
        for i in range(n):
            label = np.load(os.path.join(rend.label_dir, label_files[i]))
            frame = render_frame(rend, bake, label)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        n_o = video_frame_count(out_path)
        if n_o != n_v:
            os.remove(out_path)
            return key, "error", "帧数 {} != video.mp4 {}，已删除待重试".format(n_o, n_v)
        if snap:
            snapshot(rend, bake, key, n, output_root)
    finally:
        rend.close()
    return key, "ok", "{} 帧".format(n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keys", nargs="+", default=None,
                   help="指定样本 key: {subject}/{session}/{camera}；缺省全量")
    p.add_argument("--video_root", default="data/dexycb_videos")
    p.add_argument("--output_root", default="data/dexycb_mesh_color")
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--snap", action="store_true",
                   help="另写 _vis/ 快照并打印 frame0 物体 mask MAE")
    args = p.parse_args()

    if args.keys:
        keys = args.keys
    else:
        keys = [os.path.relpath(os.path.dirname(vp), args.video_root).replace(os.sep, "/")
                for vp in sorted(glob.glob(os.path.join(args.video_root, "**", "video.mp4"),
                                           recursive=True))]
    keys = [k for i, k in enumerate(keys) if i % args.num_shards == args.shard_idx]
    print("[shard {}/{}] 待处理 {} 个 key".format(args.shard_idx, args.num_shards, len(keys)))

    stats = {"ok": 0, "skip": 0, "error": 0}
    for key in tqdm(keys, desc="mesh_color_shard{}".format(args.shard_idx)):
        try:
            key_, status, msg = process_one(key, args.video_root, args.output_root, args.snap)
        except Exception as e:  # 单 key 异常不拖死整个分片
            key_, status, msg = key, "error", repr(e)[:200]
        stats[status] += 1
        if status != "ok":
            print("  [{}] {}: {}".format(status, key_, msg))
    print("\n[shard {}] 完成: ok={} skip={} error={}".format(
        args.shard_idx, stats["ok"], stats["skip"], stats["error"]))


if __name__ == "__main__":
    main()
