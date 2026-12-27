"""为 sim v2 条件（dexycb_sim_v2_cond_gen.py 产物）生成 correspondence 推理 3 列 filelist。

产出（--out_dir，默认 data/sim_v2_filelist/）:
  videos.txt  : data/dexycb_videos/{session}/{cam}/video.mp4（真实 RGB，72帧>=49，
                loader frame_indices=range(0,n,1)[:49] 自动取前 49 帧）
  controls.txt: data/sim_v2_conditions/{case}/{cam}/mesh_color.mp4
  prompts.txt : caption（dexycb_prompt.jsonl 按 {session}/{cam} 查）

运行（PAM 环境）:
  python appearance_gen/utils/gen_sim_v2_filelist.py
"""
import argparse
import json
import os

import decord

COND_ROOT = "data/sim_v2_conditions"
VIDEO_ROOT = "data/dexycb_videos"
SIM_ROOT = "data/sim_data_v2/diverse_grasps_15/cases"
CROPPED_VIDEO_ROOT = "data/sim_v2_videos"


def n_frames(path):
    """视频可读帧数；损坏/缺失返回 -1。"""
    try:
        return len(decord.VideoReader(path))
    except Exception:
        return -1


def load_prompt_map(jsonl_path):
    """返回 {cam_key: response}。"""
    m = {}
    with open(jsonl_path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            d = json.loads(ln)
            key = "/".join(d["video_path"].split("/")[-4:-1])
            m[key] = d["response"].strip()
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cond_root", default=COND_ROOT)
    p.add_argument("--video_root", default=VIDEO_ROOT)
    p.add_argument("--sim_root", default=SIM_ROOT,
                   help="case→session 查询根目录（input_provenance.json）")
    p.add_argument("--cropped_video_root", default=CROPPED_VIDEO_ROOT,
                   help="裁剪视频根目录；存在则优先（trimmed case 必用）")
    p.add_argument("--prompt_jsonl", default="dexycb_prompt.jsonl")
    p.add_argument("--out_dir", default="data/sim_v2_filelist")
    args = p.parse_args()

    prompt_map = load_prompt_map(args.prompt_jsonl)

    keys = []  # (case, cam, session)
    for case in sorted(os.listdir(args.cond_root)):
        case_dir = os.path.join(args.cond_root, case)
        if not os.path.isdir(case_dir) or case == "vis":
            continue
        prov = os.path.join(args.sim_root, case, "input_provenance.json")
        if not os.path.exists(prov):
            print(f"[warn] {case} 无 input_provenance.json（sim_root 不含该"
                  f" case），跳过")
            continue
        session = json.load(open(prov))["session"]
        for cam in sorted(os.listdir(case_dir)):
            ctrl = os.path.join(case_dir, cam, "mesh_color.mp4")
            crop = os.path.join(args.cropped_video_root, case, cam,
                                "video.mp4")
            video = crop if os.path.exists(crop) else os.path.join(
                args.video_root, session, cam, "video.mp4")
            cf, vf = n_frames(ctrl), n_frames(video)
            if cf != 49 or vf < 49:
                print(f"[warn] {case}/{cam} 不完整（mesh_color={cf} "
                      f"video={vf}），跳过")
                continue
            keys.append((case, cam, session))

    rows = {"videos": [], "controls": [], "prompts": []}
    missing = []
    for case, cam, session in keys:
        ck = "{}/{}".format(session, cam)
        if ck not in prompt_map:
            missing.append(ck)
            continue
        crop = os.path.join(args.cropped_video_root, case, cam, "video.mp4")
        rows["videos"].append(crop if os.path.exists(crop) else os.path.join(
            args.video_root, session, cam, "video.mp4"))
        rows["controls"].append(os.path.join(args.cond_root, case, cam,
                                             "mesh_color.mp4"))
        rows["prompts"].append(prompt_map[ck])
    if missing:
        print(f"[warn] {len(missing)} 个样本缺 caption: {missing}")

    os.makedirs(args.out_dir, exist_ok=True)
    for name, lines in rows.items():
        out = os.path.join(args.out_dir, f"{name}.txt")
        with open(out, "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        print(f"  {name}.txt : {len(lines)} 行 -> {out}")

    n = len(rows["videos"])
    assert all(len(v) == n for v in rows.values()), "filelist 行数不一致!"
    print(f"\nOK: 共 {n}/{len(keys)} 个样本，3 个 filelist 行数一致")


if __name__ == "__main__":
    main()
