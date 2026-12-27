"""gp9pairs 逐对成片: 成功/失败 上下两行, 每行 控制|生成 并排, 顶部标签。

输入: eval_res/gt52pairs9_corr_chain/{case}/840412060917/full/{control_full,generated_full}.mp4
输出: gp9pairs/outputs/{object}_pair_ours.mp4 (两行×2列, 720x480 每 tile)

运行(PAM 或 hamer3, 只需 cv2/numpy):
  python gp9pairs/make_pair_videos.py
"""
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(ROOT, "..", "eval_res", "gt52pairs9_corr_chain")
OUT = os.path.join(ROOT, "outputs")
CAM = "840412060917"
OBJ_NAME = {
    "005_tomato_soup_can": "005 tomato soup can",
    "007_tuna_fish_can": "007 tuna fish can",
    "009_gelatin_box": "009 gelatin box",
    "011_banana": "011 banana",
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_all(path):
    cap = cv2.VideoCapture(path)
    fs = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fs.append(f)
    cap.release()
    return fs


def label(img, lines):
    for i, (txt, color) in enumerate(lines):
        cv2.putText(img, txt, (12, 30 + 30 * i), FONT, 0.85, (0, 0, 0), 5,
                    cv2.LINE_AA)
        cv2.putText(img, txt, (12, 30 + 30 * i), FONT, 0.85, color, 2,
                    cv2.LINE_AA)
    return img


def main():
    with open(os.path.join(ROOT, "pairs_sel.json")) as f:
        pairs = json.load(f)
    os.makedirs(OUT, exist_ok=True)
    for obj, succ, fail in pairs:
        rows = []
        for case, tag, color in ((succ, "SUCCESS (sim)", (80, 220, 80)),
                                 (fail, "FAILURE (sim)", (80, 80, 230))):
            d = os.path.join(EVAL, case, CAM, "full")
            ctrl = read_all(os.path.join(d, "control_full.mp4"))
            gen = read_all(os.path.join(d, "generated_full.mp4"))
            n = min(len(ctrl), len(gen))
            assert n > 0, "缺生成结果: {}".format(d)
            tile = [cv2.resize(g, (720, 480)) for g in gen[:n]]
            row = [np.hstack([c, g]) for c, g in zip(ctrl[:n], tile)]
            lab = [("CONTROL | OURS: {}".format(OBJ_NAME[obj]),
                    (255, 255, 255)), (tag, color)]
            rows.append([label(fr, lab) for fr in row])
        n = min(len(rows[0]), len(rows[1]))
        frames = [np.vstack([rows[0][i], rows[1][i]]) for i in range(n)]
        out_path = os.path.join(OUT, "{}_pair_ours.mp4".format(obj))
        w = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 15,
                            (1360, 960))
        for fr in frames:
            w.write(fr)
        w.release()
        print("{}  {} 帧 -> {}".format(obj, n, out_path))


if __name__ == "__main__":
    main()
