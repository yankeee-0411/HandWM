"""按运动量为每个 sim case 规划链式生成窗口，产出 window_plan.json。

窗口长 49 帧@15fps=3.2s，链式覆盖 [0, t_end]。窗口 [t0, min(t0+3.2, t_end)]
为"动态"判据：窗口内物体或手腕相对窗口起点的最大偏移 >= --motion_thresh（默认
1cm，静态 hold 段典型 <=0.7cm）。静态尾窗不生成（用户 2026-09-25 决策：控制流
静止段不进成片）；首窗无条件保留。

运行（PAM 或 hamer3 均可，只需 numpy）:
  python appearance_gen/utils/plan_sim_windows.py
"""
import argparse
import glob
import json
import os

import numpy as np

WIN_LEN = 48 / 15.0  # 49 帧窗口 = 3.2s


def window_plan(case_dir, motion_thresh):
    """返回 (保留的窗口起始秒列表, [(obj_cm, hand_cm, keep)...])。"""
    obj = np.load(os.path.join(case_dir, "sim_object_trajectory.npz"))
    to, po = obj["time"], obj["traj"][:, :3]
    hand = np.load(os.path.join(case_dir, "hand_sim_trajectory.npz"))
    th, pw = hand["time"], hand["pose_m"][:, 48:51]
    t_end, t0, k = float(to[-1]), 0.0, 0
    wins, stats = [], []
    while True:
        t1 = min(t0 + WIN_LEN, t_end)
        mo = (to >= t0) & (to <= t1)
        ho = (th >= t0) & (th <= t1)
        d_obj = float(np.linalg.norm(po[mo] - po[mo][0], axis=1).max()) * 100
        d_hand = float(np.linalg.norm(pw[ho] - pw[ho][0], axis=1).max()) * 100
        keep = (k == 0) or (max(d_obj, d_hand) >= motion_thresh)
        if keep:
            wins.append(round(t0, 3))
        stats.append((round(d_obj, 2), round(d_hand, 2), keep))
        if t1 >= t_end:
            break
        t0 += WIN_LEN
        k += 1
    return wins, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim_root",
                   default="data/sim_data_v2/first_frame_grasps_10/cases")
    p.add_argument("--out", default="data/sim_v2_ff10_full/window_plan.json")
    p.add_argument("--motion_thresh", type=float, default=1.0,
                   help="动态判据：窗口内最大偏移 cm（默认 1.0）")
    args = p.parse_args()

    plan = {}
    print("{:<72} {:<22} {}".format("case", "windows(t0s)", "obj/hand cm"))
    for case_dir in sorted(glob.glob(os.path.join(args.sim_root, "*"))):
        if not os.path.isdir(case_dir):
            continue
        case = os.path.basename(case_dir)
        if not os.path.exists(os.path.join(case_dir,
                                           "input_provenance.json")):
            continue
        wins, stats = window_plan(case_dir, args.motion_thresh)
        plan[case] = {"windows": wins, "excursions_cm": stats}
        ss = ["{:.1f}/{:.1f}{}".format(o, h, "*" if keep else " x")
              for o, h, keep in stats]
        print("{:<72} {:<22} {}".format(case, str(wins), " ".join(ss)))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(plan, f, indent=1)
    n = sum(len(v["windows"]) for v in plan.values())
    print("\n{} cases, {} windows -> {}".format(len(plan), n, args.out))


if __name__ == "__main__":
    main()
