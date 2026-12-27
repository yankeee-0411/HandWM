"""sim_data_v2（diverse_grasps_15）→ correspondence 模型唯一控制流 mesh_color 渲染。

与 dexycb_sim_cond_gen.py（v1，4 条件版）的差异:
  1. 条件只有 mesh_color（黑底彩色手物渲染，correspondence 模型 control 槽位），
     不再产出 edge/depth/labels。
  2. 手 = case 的 hand_sim_trajectory.npz（用户单目 MANO 重建，betas 用 hand_betas.npy），
     目标物 = TRELLIS 重建 mesh（mesh_scaled.obj 带纹理），均为重建资产、非 GT。
  3. sim 世界系 = 标定 master 相机光学系（已实测: 初始位姿 vs master GT 差 1.2cm），
     其余相机经 extrinsics c2w 变换顶点（pose_m 参数不动）。
  4. 干扰物（ycb_ids[1:]）保留各相机 GT 位姿（静态），颜色照训练首帧烘焙。

时间轴: 轨迹 200Hz，重采样到 t=i/15（i=0..48，恰 49 帧）；
sim t=0 = 源视频帧 source_first_image_frame（case 无该字段则 0，即源未 trim），
真实视频同起点裁 49 帧（I2V 条件图取 videos.txt 首帧，必须对齐）。

输出: data/sim_v2_conditions/{case}/{cam}/mesh_color.mp4（fps=15, 640x480；
      --win_starts 多窗口时为 mesh_color_w{k}.mp4）
      data/sim_v2_videos/{case}/{cam}/video.mp4（裁剪 49 帧，I2V 首帧来源）
      data/sim_v2_conditions/vis/{case}_{cam}_frame{i:03d}.png（RGB|overlay|渲染 三联）
幂等: mesh_color.mp4 与裁剪视频均 49 帧则 skip；写完重读帧数不符则删除报 error
（cv2.VideoWriter 会静默丢帧）。

运行（hamer3 环境）:
  EGL_DEVICE_ID=4 python \
      appearance_gen/utils/dexycb_sim_v2_cond_gen.py \
      --cases 03_20200709-subject-01_20200709_142211_lateral_attempt
"""
import argparse
import json
import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import torch
import trimesh
import yaml
import pyrender
from scipy.spatial.transform import Rotation, Slerp

from dexycb_edge_vis_v2 import CV2GL, DEX_YCB_DIR, FPS, H, W, EdgeRenderer, overlay_gt
from dexycb_mesh_color_gen import (GAMMA, HAND_LIGHT, SKIN_RGB, bake_object,
                                   build_scene, make_baked_mesh,
                                   video_frame_count)

SIM_ROOT = "data/sim_data_v2/diverse_grasps_15/cases"
COND_ROOT = "data/sim_v2_conditions"
VIDEO_ROOT = "data/dexycb_videos"
VIDEO_OUT_ROOT = "data/sim_v2_videos"
N_FRAMES = 49
GAMMA = 2.2   # 抵消 pyrender 输出 pow(1/2.2)


def load_extrinsics(session):
    """返回 ({cam: (R_c2w, t_c2w)}, master 序号)。extrinsics 是 camera→world。

    注意 12 个数是行主序 3x4 矩阵 [R|t]，必须 reshape(3,4) 后按列切
    （照 v1 dexycb_sim_cond_gen.load_extrinsics；按前 9 后 3 切是错的，
    会把 t 元素混进 R——已实测预测位姿与 GT 三位小数一致）。"""
    meta = yaml.safe_load(open(os.path.join(DEX_YCB_DIR, session, "meta.yml")))
    ex = yaml.load(open(os.path.join(
        DEX_YCB_DIR, "calibration", "extrinsics_{}".format(meta["extrinsics"]),
        "extrinsics.yml")), Loader=yaml.FullLoader)
    cams = {}
    for cam, e in ex["extrinsics"].items():
        if cam == "apriltag":
            continue
        T = np.array(e).reshape(3, 4)
        cams[cam] = (T[:, :3], T[:, 3])
    return cams, ex["master"]


def resample_sim(case_dir, t_out):
    """手 pose_m 最近邻 + 物体轨迹（平移线性 / wxyz 四元数 slerp）重采样到 t_out。"""
    hand = np.load(os.path.join(case_dir, "hand_sim_trajectory.npz"))
    th = hand["time"]
    idx = np.abs(th[None, :] - t_out[:, None]).argmin(axis=1)
    pose_m = hand["pose_m"][idx]

    obj = np.load(os.path.join(case_dir, "sim_object_trajectory.npz"))
    to, traj = obj["time"], obj["traj"]
    trans = np.stack([np.interp(t_out, to, traj[:, k]) for k in range(3)], axis=1)
    # traj 四元数是 scalar-first(wxyz)，scipy.from_quat 要 scalar-last，须翻转
    rot = Slerp(to, Rotation.from_quat(
        np.concatenate([traj[:, 4:], traj[:, 3:4]], axis=1)))
    quat = rot(t_out).as_quat()  # xyzw
    return pose_m, np.concatenate([trans, quat], axis=1)


def load_textured_mesh(mesh_dir):
    """TRELLIS 纹理 mesh。

    注意: pyrender mesh.frag 对纹理先做 sRGB->linear（L155-158）、输出端统一
    pow(1/2.2)（L446），纹理路径端到端伽马中性，纹理原样即可；
    预 ^GAMMA 补偿只适用于不做 sRGB 解码的顶点色路径（训练烘焙约定）。"""
    tm = trimesh.load(os.path.join(mesh_dir, "mesh_scaled.obj"), process=False)
    tm.visual.material.image = tm.visual.material.image.convert("RGB")
    return tm


def textured_mesh_at(tm, verts_cv):
    """把纹理 mesh 顶点换成相机系顶点后转 pyrender（UV/材质保留）。

    pyrender 内部材质 alphaMode 为 BLEND，与 make_baked_mesh 同样改回 OPAQUE
    （黑底下 BLEND 会引入排序伪影）。"""
    out = tm.copy()
    out.vertices = verts_cv @ CV2GL.T
    mesh = pyrender.Mesh.from_trimesh(out, smooth=True)
    for prim in mesh.primitives:
        prim.material.alphaMode = "OPAQUE"
        # SimpleMaterial 转换链不设 metallic，默认 1.0 会变纯金属镜面发黑
        prim.material.metallicFactor = 0.0
        prim.material.roughnessFactor = 1.0
    return mesh


def sim_hand_mesh(rend, pose_m, w2c):
    """手（case betas FK）→ 相机系顶点 → 肤色 Lambert 顶点色 mesh。

    Lambert 公式照 dexycb_mesh_color_gen.hand_rgba，只加 world→cam 一步。
    """
    verts = rend.mano_verts(pose_m)
    if w2c is not None:
        verts = (verts - w2c[1]) @ w2c[0]
    gl = verts @ CV2GL.T
    n = trimesh.Trimesh(gl, rend.mano.faces, process=False).vertex_normals
    l = HAND_LIGHT / np.linalg.norm(HAND_LIGHT)
    sh = np.clip(0.45 + 0.35 * np.maximum(n @ l, 0) + 0.30 * n[:, 2], 0, 1)
    lin = (SKIN_RGB[None, :] / 255.0 * sh[:, None]) ** GAMMA
    rgba = np.concatenate([(lin * 255).astype(np.uint8),
                           np.full((len(gl), 1), 255, np.uint8)], axis=1)
    # 传相机系 verts：make_baked_mesh 内部做 CV2GL（gl 已用于法线，再传会二次翻转
    # 把手放到相机背后被裁掉）
    return make_baked_mesh(verts, rend.mano.faces, rgba)


def bake_distractors(rend, ycb_ids, frame=0):
    """干扰物 frame 帧顶点色烘焙。返回 {j: (V,4) uint8}，照训练 bake_key_colors。

    全部物体都烘焙（目标物体渲染不用烘焙色，多烘焙一项无害）——目标可能不在
    索引 0（gt52 包），干扰物可含索引 0。"""
    lab = np.load(os.path.join(rend.label_dir,
                               "labels_{:06d}.npz".format(frame)))
    rgb = cv2.cvtColor(cv2.imread(os.path.join(
        rend.label_dir, "color_{:06d}.jpg".format(frame))), cv2.COLOR_BGR2RGB)
    return {j: bake_object(rend, rgb, lab["seg"], yid,
                           lab["pose_y"][j].reshape(3, 4), mesh)
            for j, (yid, mesh) in enumerate(zip(ycb_ids, rend.obj_meshes))}

def read_video_frame(path, idx):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("无法读取 {} 帧 {}".format(path, idx))
    return f


def crop_video(src, out_path, start, n=N_FRAMES):
    """裁 src[start:start+n] -> out_path（尾部越界复制末帧）。I2V 条件图取
    videos.txt 首帧，trimmed case（sim t=0=原视频帧 start）必须对齐裁剪。"""
    cap = cv2.VideoCapture(src)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    w = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    last = None
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start + i)
        ok, f = cap.read()
        if ok:
            last = f
        w.write(last)
    cap.release()
    w.release()
    m = video_frame_count(out_path)
    if m != n:
        os.remove(out_path)
        raise RuntimeError("裁剪视频帧数 {} != {}，已删除待重试".format(m, n))


def process_one(case, cam, w2c, bake_frames=(0, N_FRAMES // 2, N_FRAMES - 1),
                win_starts=None, t_grid="window"):
    """渲染一个 case×cam 的 mesh_color.mp4。win_starts=多窗口起始秒列表（49 帧
    窗口装不下长仿真时分段覆盖，窗口 k 文件名带 _w{k} 后缀）；None=单窗口 t=0，
    文件名不带后缀。t0>0 的窗口真实视频常不够长：I2V 首帧按仿真↔真实线性映射
    取最接近帧+尾部复制（近似，非精确对齐）。
    t_grid="uniform"：平均拆样——全轨迹 linspace(0, t_end, 49) 采 49 帧（时间上
    快进 ~2.5×），仅允许单窗 [0.0]；干扰物位姿/vis 面板按时间比例映射真实帧。
    返回 (key, status, msg)。"""
    case_dir = os.path.join(SIM_ROOT, case)
    out_dir = os.path.join(COND_ROOT, case, cam)
    prov = json.load(open(os.path.join(case_dir, "input_provenance.json")))
    session = prov["session"]
    start = prov.get("source_first_image_frame") or 0
    wins = [(k, 0.0 if t0 is None else float(t0),
             "" if t0 is None else "_w{}".format(k))
            for k, t0 in enumerate(win_starts or [None])]
    targets = [(k, t0, sfx,
                os.path.join(out_dir, "mesh_color{}.mp4".format(sfx)),
                os.path.join(VIDEO_OUT_ROOT, case, cam,
                             "video{}.mp4".format(sfx)))
               for k, t0, sfx in wins]
    if all(os.path.exists(m) and video_frame_count(m) == N_FRAMES
           and os.path.exists(v) and video_frame_count(v) == N_FRAMES
           for _, _, _, m, v in targets):
        return "{}/{}".format(case, cam), "skip", "已存在"

    video_path = os.path.join(VIDEO_ROOT, session, cam, "video.mp4")
    n_real = int(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FRAME_COUNT))
    t_end = float(np.load(os.path.join(
        case_dir, "sim_object_trajectory.npz"))["time"][-1])
    tm = load_textured_mesh(os.path.join(case_dir, "mesh"))

    rend = EdgeRenderer("{}/{}".format(session, cam))
    rend.betas = torch.tensor(
        np.load(os.path.join(case_dir, "hand_betas.npy"))[None]).float()
    if t_grid == "uniform" and len(targets) != 1:
        return ("{}/{}".format(case, cam), "error",
                "t_grid=uniform 仅支持单窗 [0.0]")
    try:
        bake = bake_distractors(rend, rend.ycb_ids, start)
        # 目标物体（换成仿真轨迹 mesh 渲染）须从干扰物中排除：gt52 包的目标
        # ycb_id 在 request.json（常非 ycb_ids[0]，否则目标会以 GT 静态位姿
        # 再渲染一遍 = 双物体）；旧 sim_data_v2 布局无 request.json 时回退索引 0。
        req = os.path.join(case_dir, "request.json")
        target_id = (json.load(open(req))["ycb_id"] if os.path.exists(req)
                     else rend.ycb_ids[0])
        os.makedirs(out_dir, exist_ok=True)
        for k, t0, sfx, out_path, crop_path in targets:
            if (os.path.exists(out_path)
                    and video_frame_count(out_path) == N_FRAMES
                    and os.path.exists(crop_path)
                    and video_frame_count(crop_path) == N_FRAMES):
                continue
            if t_grid == "uniform":
                t_out = np.linspace(0.0, t_end, N_FRAMES)
            else:
                t_out = np.minimum(t0 + np.arange(N_FRAMES) / float(FPS),
                                   t_end)
            pose_ms, obj_traj = resample_sim(case_dir, t_out)
            crop_start = start if t0 == 0 else int(min(
                start + round(t0 * (n_real - 1 - start) / t_end), n_real - 1))
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     FPS, (W, H))
            ious = []
            for i in range(N_FRAMES):
                meshes = []
                if np.abs(pose_ms[i]).max() > 0:
                    meshes.append(sim_hand_mesh(rend, pose_ms[i], w2c))
                q = obj_traj[i, 3:]  # xyzw scalar-last
                R = Rotation.from_quat(q).as_matrix()
                verts_w = np.asarray(tm.vertices) @ R.T + obj_traj[i, :3]
                if w2c is not None:
                    verts_w = (verts_w - w2c[1]) @ w2c[0]
                meshes.append(textured_mesh_at(tm, verts_w))
                if t_grid == "uniform":
                    lab_i = min(start + int(round(
                        t_out[i] * (n_real - 1 - start) / t_end)), n_real - 1)
                else:
                    lab_i = start + i
                lab = np.load(os.path.join(
                    rend.label_dir, "labels_{:06d}.npz".format(lab_i)))
                for j, mesh in enumerate(rend.obj_meshes):
                    if rend.ycb_ids[j] == target_id:   # 目标物体换成仿真 mesh
                        continue
                    py = lab["pose_y"][j]
                    if py.ndim == 3:
                        py = py.reshape(3, 4)
                    if np.abs(py).max() > 0:
                        meshes.append(make_baked_mesh(
                            rend.obj_verts(mesh, py), np.asarray(mesh.faces),
                            bake[j]))
                scene = build_scene(rend, meshes)
                color, depth = rend.renderer.render(scene)
                writer.write(cv2.cvtColor(color, cv2.COLOR_RGB2BGR))

                gt_seg = lab["seg"]
                inter = ((depth > 0) & (gt_seg > 0)).sum()
                union = ((depth > 0) | (gt_seg > 0)).sum()
                if union > 0:
                    ious.append(inter / union)
                if i in bake_frames:
                    gt = cv2.cvtColor(read_video_frame(
                        video_path, lab_i if t_grid == "uniform"
                        else min(crop_start + i, n_real - 1)),
                        cv2.COLOR_BGR2RGB)
                    panel = np.concatenate(
                        [gt, overlay_gt(gt, color, depth), color], axis=1)
                    vis_dir = os.path.join(COND_ROOT, "vis")
                    os.makedirs(vis_dir, exist_ok=True)
                    cv2.imwrite(os.path.join(
                        vis_dir, "{}{}{}_frame{:03d}.png".format(
                            case, cam, sfx, i)),
                        cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            writer.release()
            n_o = video_frame_count(out_path)
            if n_o != N_FRAMES:
                os.remove(out_path)
                return ("{}/{}".format(case, cam), "error",
                        "帧数 {} != {}，已删除待重试".format(n_o, N_FRAMES))
            iou = float(np.mean(ious)) if ious else float("nan")
            print("  [{}] mesh_color{}(t0={:.2f}s,首帧=真实帧{}) 49 帧, "
                  "渲染vs GT-seg IoU mean={:.3f} frame0={:.3f}".format(
                      out_path, sfx, t0, crop_start, iou, ious[0]))
            crop_video(video_path, crop_path, crop_start)
    finally:
        rend.close()
    return "{}/{}".format(case, cam), "ok", "49 帧"


def main():
    global SIM_ROOT, COND_ROOT, VIDEO_OUT_ROOT
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", default=None,
                   help="case 目录名；缺省全量 15 个")
    p.add_argument("--cams", nargs="+", default=None,
                   help="只渲染指定相机（冒烟用）；缺省全 8 个")
    p.add_argument("--sim_root", default=SIM_ROOT, help="仿真 case 根目录")
    p.add_argument("--cond_root", default=COND_ROOT, help="mesh_color 输出根目录")
    p.add_argument("--video_out_root", default=VIDEO_OUT_ROOT,
                   help="裁剪真实视频输出根目录")
    p.add_argument("--win_starts", nargs="+", type=float, default=None,
                   help="多窗口起始秒（分段覆盖长仿真，如 0 2.4 4.8）；"
                        "缺省单窗口 t=0")
    p.add_argument("--win_plan_json", default=None,
                   help="plan_sim_windows.py 产物，按 case 取窗口列表"
                        "（优先于 --win_starts）")
    p.add_argument("--t_grid", choices=["window", "uniform"], default="window",
                   help="window=每窗 t0+i/15（时间速率正确）；"
                        "uniform=全轨迹 linspace(0,t_end,49) 平均拆样（快进）")
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    args = p.parse_args()

    SIM_ROOT, COND_ROOT, VIDEO_OUT_ROOT = (
        args.sim_root, args.cond_root, args.video_out_root)

    plan = None
    if args.win_plan_json:
        with open(args.win_plan_json) as f:
            plan = {k: v["windows"] for k, v in json.load(f).items()}

    cases = args.cases
    if not cases:
        cases = sorted(os.listdir(SIM_ROOT))

    jobs = []
    for case in cases:
        session = json.load(open(os.path.join(
            SIM_ROOT, case, "input_provenance.json")))["session"]
        cams, master = load_extrinsics(session)
        for cam in (args.cams or sorted(cams)):
            w2c = None if cam == master else cams[cam]
            jobs.append((case, cam, w2c))
    jobs = [j for i, j in enumerate(jobs)
            if i % args.num_shards == args.shard_idx]
    print("[shard {}/{}] 待处理 {} 个 case×cam".format(
        args.shard_idx, args.num_shards, len(jobs)))

    stats = {"ok": 0, "skip": 0, "error": 0}
    for case, cam, w2c in jobs:
        try:
            _, status, msg = process_one(
                case, cam, w2c,
                win_starts=plan.get(case) if plan else args.win_starts,
                t_grid=args.t_grid)
        except Exception as e:  # 单样本异常不拖死整个分片
            status, msg = "error", repr(e)[:200]
        stats[status] += 1
        if status != "ok":
            print("  [{}] {}/{}: {}".format(status, case, cam, msg))
    print("\n[shard {}] 完成: ok={} skip={} error={}".format(
        args.shard_idx, stats["ok"], stats["skip"], stats["error"]))


if __name__ == "__main__":
    main()
