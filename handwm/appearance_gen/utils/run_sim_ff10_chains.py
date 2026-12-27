"""sim_ff10 全量链式推理调度器。

每 (case, cam) 为一条链：按 window_plan.json 的窗口顺序串行生成——窗口 0 种子=
裁剪真实视频（video_w0.mp4，起始于 source_first_image_frame），窗口 k>=1 种子=
上一窗口生成结果的末帧（写 49 帧种子视频供 loader）。链间互相独立，按 GPU 分
worker 并行；单窗口推理直调 demo_run_correspondence_dexycb.py（--num_samples 1
--num_shards 1，规避单分片 num_samples=-1 空区间坑）。链完成后拼接
full/{generated_full,control_full,side_by_side}.mp4（窗口首帧去重）。

断点续跑：已存在且 49 帧的 generated_0000.mp4 / full 产物直接跳过。

运行（PAM 环境，repo 根目录）:
  python appearance_gen/utils/run_sim_ff10_chains.py \
    --plan data/sim_v2_ff10_full/window_plan.json \
    --transformer_path exps/<run>/checkpoint-8000/transformer \
    --gpus 0,1,2,3,4,5,6,7
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from gen_sim_v2_filelist import load_prompt_map

N_FRAMES = 49


def n_frames(path):
    """cv2 读帧数；损坏/缺失返回 -1。"""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def build_seed(prev_generated, seed_path):
    """取上一窗口生成结果末帧，写 49 帧种子视频（loader 只用首帧做 I2V）。"""
    cap = cv2.VideoCapture(prev_generated)
    cap.set(cv2.CAP_PROP_POS_FRAMES, N_FRAMES - 1)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("无法读取种子帧 {}".format(prev_generated))
    w = cv2.VideoWriter(seed_path, cv2.VideoWriter_fourcc(*"mp4v"), 15,
                        (frame.shape[1], frame.shape[0]))
    for _ in range(N_FRAMES):
        w.write(frame)
    w.release()
    if n_frames(seed_path) != N_FRAMES:
        os.remove(seed_path)
        raise RuntimeError("种子视频帧数不符，已删除待重试")


def write_filelist(fl_dir, video, control, prompt):
    os.makedirs(fl_dir, exist_ok=True)
    for name, lines in (("videos", [video]), ("controls", [control]),
                        ("prompts", [prompt])):
        with open(os.path.join(fl_dir, name + ".txt"), "w") as f:
            f.write("\n".join(lines) + "\n")


def run_window(case, cam, k, gpu, args, prompt):
    """生成链内第 k 窗。返回 "ok"/"skip"。失败抛异常。"""
    eval_dir = os.path.join(args.eval_root, case, cam, "w{}".format(k))
    os.makedirs(eval_dir, exist_ok=True)   # cv2.VideoWriter 目录不存在会静默失败
    generated = os.path.join(eval_dir, "generated", "generated_0000.mp4")
    if os.path.exists(generated) and n_frames(generated) == N_FRAMES:
        return "skip"

    control = os.path.join(args.cond_root, case, cam,
                           "mesh_color_w{}.mp4".format(k))
    if n_frames(control) != N_FRAMES:
        raise RuntimeError("控制流缺失或不完整: {}".format(control))
    seed = os.path.join(eval_dir, "seed.mp4")
    if k == 0:
        video = os.path.join(args.video_out_root, case, cam,
                             "video_w0.mp4")
        if n_frames(video) != N_FRAMES:
            raise RuntimeError("裁剪视频缺失: {}".format(video))
    else:
        prev = os.path.join(args.eval_root, case, cam,
                            "w{}".format(k - 1), "generated",
                            "generated_0000.mp4")
        if n_frames(prev) != N_FRAMES:
            raise RuntimeError("上一窗口结果缺失，链断裂: {}".format(prev))
        if not (os.path.exists(seed) and n_frames(seed) == N_FRAMES):
            build_seed(prev, seed)
        video = seed
    fl_dir = os.path.join(eval_dir, "filelist")
    write_filelist(fl_dir, video, control, prompt)

    log_dir = os.path.join(eval_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(log_dir, "infer_w{}.log".format(k)), "w") as logf:
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu),
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                   PYTHONNOUSERSITE="1")
        cmd = [sys.executable, os.path.join("testing",
                                            "demo_run_correspondence_dexycb.py"),
               "--model_path", args.model_path,
               "--transformer_path", args.transformer_path,
               "--data_root", ".",
               "--caption_column", os.path.join(fl_dir, "prompts.txt"),
               "--video_column", os.path.join(fl_dir, "videos.txt"),
               "--control_column", os.path.join(fl_dir, "controls.txt"),
               "--evaluation_dir", eval_dir,
               "--device", "cuda:0",
               "--num_samples", "1", "--num_shards", "1",
               "--seed", str(args.seed)]
        subprocess.run(cmd, cwd=".", env=env, stdout=logf,
                       stderr=subprocess.STDOUT, timeout=3600, check=True)
    if n_frames(generated) != N_FRAMES:
        raise RuntimeError("生成帧数不符，见 {}/logs/infer_w{}.log".format(
            eval_dir, k))
    print("  [{}] {}/{} w{} done ({:.0f}s)".format(
        gpu, case, cam, k, time.time() - t0), flush=True)
    return "ok"


def concat_chain(case, cam, windows, args):
    """窗口首帧去重后拼接：49*n-(n-1) 帧。"""
    out_dir = os.path.join(args.eval_root, case, cam, "full")
    expect = N_FRAMES * len(windows) - (len(windows) - 1)
    out = os.path.join(out_dir, "side_by_side.mp4")
    if os.path.exists(out) and n_frames(out) == expect:
        return "skip"

    def read_all(p):
        cap = cv2.VideoCapture(p)
        fs = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fs.append(f)
        cap.release()
        return fs

    gen, ctrl = [], []
    for i in range(len(windows)):
        g = read_all(os.path.join(args.eval_root, case, cam, "w{}".format(i),
                                  "generated", "generated_0000.mp4"))
        c = read_all(os.path.join(args.cond_root, case, cam,
                                  "mesh_color_w{}.mp4".format(i)))
        if len(g) != N_FRAMES or len(c) != N_FRAMES:
            raise RuntimeError("w{} 帧数异常 gen={} ctrl={}".format(
                i, len(g), len(c)))
        gen.extend(g if i == 0 else g[1:])
        ctrl.extend(c if i == 0 else c[1:])
    os.makedirs(out_dir, exist_ok=True)

    def write(path, size, frames):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 15, size)
        for f in frames:
            w.write(f)
        w.release()
        return n_frames(path)

    assert write(os.path.join(out_dir, "generated_full.mp4"), (720, 480),
                 gen) == expect
    assert write(os.path.join(out_dir, "control_full.mp4"), (640, 480),
                 ctrl) == expect
    side = [None] * len(gen)
    for i, (c, g) in enumerate(zip(ctrl, gen)):
        side[i] = np.hstack([c, cv2.resize(g, (640, 480))])
    assert write(os.path.join(out_dir, "side_by_side.mp4"), (1280, 480),
                 side) == expect
    print("  [full] {}/{} 拼接 {} 帧".format(case, cam, expect), flush=True)
    return "ok"


def worker(gpu, chains, stats, lock):
    while True:
        with lock:
            if not chains:
                return
            case, cam, windows, prompt = chains.pop(0)
        try:
            for k in range(len(windows)):
                run_window(case, cam, k, gpu, args, prompt)
            concat_chain(case, cam, windows, args)
            with lock:
                stats["ok"] += 1
        except Exception as e:
            print("  [fail] {}/{}: {}".format(case, cam, repr(e)[:200]),
                  flush=True)
            with lock:
                stats["fail"] += 1


def main():
    global args, PROMPTS
    p = argparse.ArgumentParser()
    p.add_argument("--plan", default="data/sim_v2_ff10_full/window_plan.json")
    p.add_argument("--transformer_path", required=True)
    p.add_argument("--model_path", default="ckpts/CogVideoX-5b-I2V")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--cond_root", default="data/sim_v2_ff10_conditions")
    p.add_argument("--video_out_root", default="data/sim_v2_ff10_videos")
    p.add_argument("--eval_root", default="eval_res/sim_v2_ff10_full")
    p.add_argument("--sim_root",
                   default="data/sim_data_v2/first_frame_grasps_10/cases",
                   help="查 case→session（caption key 用）")
    p.add_argument("--prompt_jsonl", default="dexycb_prompt.jsonl")
    p.add_argument("--cases", nargs="+", default=None)
    p.add_argument("--cams", nargs="+", default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.plan) as f:
        plan = json.load(f)
    PROMPTS = load_prompt_map(args.prompt_jsonl)

    chains = []
    for case in sorted(plan):
        if args.cases and case not in args.cases:
            continue
        case_cond = os.path.join(args.cond_root, case)
        if not os.path.isdir(case_cond):
            print("[warn] {} 无控制流目录（先渲染），跳过".format(case))
            continue
        cams = sorted(x for x in os.listdir(case_cond)
                      if os.path.isdir(os.path.join(case_cond, x)))
        prov = os.path.join(args.sim_root, case, "input_provenance.json")
        session = json.load(open(prov))["session"]
        for cam in cams:
            if args.cams and cam not in args.cams:
                continue
            if "/".join([session, cam]) not in PROMPTS:
                print("[warn] {}/{} 缺 caption，跳过".format(case, cam))
                continue
            chains.append((case, cam, plan[case]["windows"],
                           PROMPTS["/".join([session, cam])]))
    total_w = sum(len(c[2]) for c in chains)
    print("[chain] {} 条链, {} 个窗口生成, GPU {}".format(
        len(chains), total_w, args.gpus), flush=True)

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip() != ""]
    queue_chains = list(chains)
    stats = {"ok": 0, "fail": 0}
    lock = threading.Lock()
    threads = [threading.Thread(target=worker,
                                args=(g, queue_chains, stats, lock))
               for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("\n[done] 链 ok={} fail={}".format(stats["ok"], stats["fail"]),
          flush=True)
    if stats["fail"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
