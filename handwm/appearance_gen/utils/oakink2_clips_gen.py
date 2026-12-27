"""OakInk2 单位切片：PNG 帧 -> 49 帧 video.mp4（848x480 原生，15fps，mp4v）。

单位定义（全管线统一口径）：appearance_gen/utils/oakink2_videos.txt 第 i 行
`videos/{seq}/{serial}/{clip_idx}/video.mp4` -> 本地
`{OAKINK2_DATA_ROOT}/{seq}/{serial}/` 有序 PNG 列表的第 clip_idx 个非重叠 49 帧块
（块 = 连续 49 个 PNG 条目，stride-5 命名，帧号即 anno 索引）。
产物：{OUT_ROOT}/{seq}/{serial}/{clip_idx}/video.mp4 + units.json（每单位的 PNG 帧号台账，
供 mesh_color/条件/GT 关键点按帧号查 anno）。

幂等：video.mp4 已存在且帧数=49 且 units.json 有台账则跳过。
划分对齐：oakink2_videos.txt 前 3000 行 = train，后 2000 行 = val（评测取 val 前 1600）。

运行（本机 CPU 多进程即可）:
  python appearance_gen/utils/oakink2_clips_gen.py --num_workers 16            # 全量，val 段优先
  python appearance_gen/utils/oakink2_clips_gen.py --only_val                  # 只做 val 2000
  python appearance_gen/utils/oakink2_clips_gen.py --limit 8 --only_val       # smoke
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
from tqdm import tqdm

VIDEO_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oakink2_videos.txt")
OAKINK2_DATA_ROOT = "data/OakInk-v2_extracted/data"
OUT_ROOT = "data/oakink2_clips"
FRAMES_PER_UNIT = 49
FPS = 15
TRAIN_ROWS = 3000  # 前 3000 行 train / 后 2000 行 val


def parse_units():
    """返回 [(row_idx, seq, serial, clip_idx, is_val), ...]，保持文件行序。"""
    units = []
    with open(VIDEO_LIST) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rel = line.split("videos/", 1)[1]  # {seq}/{serial}/{clip}/video.mp4
            seq, serial, clip = rel.split("/")[:3]
            units.append((i, seq, serial, int(clip), i >= TRAIN_ROWS))
    return units


def process_unit(task):
    row_idx, seq, serial, clip, is_val = task
    src_dir = os.path.join(OAKINK2_DATA_ROOT, seq, serial)
    out_dir = os.path.join(OUT_ROOT, seq, serial, str(clip))
    out_mp4 = os.path.join(out_dir, "video.mp4")
    units_json = os.path.join(out_dir, "units.json")
    try:
        if os.path.exists(out_mp4) and os.path.exists(units_json):
            n = _frame_count(out_mp4)
            if n == FRAMES_PER_UNIT:
                return seq, serial, clip, "skip"
        pngs = sorted(f for f in os.listdir(src_dir) if f.endswith(".png"))
        start = clip * FRAMES_PER_UNIT  # clip 为 0 基块号（官方目录口径，实测含 0 且 max=块数-1）
        block = pngs[start:start + FRAMES_PER_UNIT]
        if len(block) < FRAMES_PER_UNIT:
            return seq, serial, clip, f"error: only {len(block)} pngs"
        stems = [int(os.path.splitext(f)[0]) for f in block]
        os.makedirs(out_dir, exist_ok=True)
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                                 (848, 480))
        for f in block:
            img = cv2.imread(os.path.join(src_dir, f))
            if img is None:
                writer.release()
                return seq, serial, clip, f"error: unreadable {f}"
            writer.write(img)
        writer.release()
        with open(units_json, "w") as f:
            json.dump(dict(seq=seq, serial=serial, clip=clip, row=row_idx, is_val=is_val,
                           png_files=block, frame_ids=stems,
                           height=480, width=848, fps=FPS), f, indent=1)
        return seq, serial, clip, "ok"
    except Exception as e:  # noqa: BLE001
        return seq, serial, clip, f"error: {repr(e)[:160]}"


def _frame_count(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def main():
    global OUT_ROOT
    default_root = OUT_ROOT
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default=default_root)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--only_val", action="store_true", help="只处理 val 段（后 2000 行）")
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 个单位（smoke）")
    args = p.parse_args()

    OUT_ROOT = args.out_root

    units = parse_units()
    if args.only_val:
        units = [u for u in units if u[4]]
    # val 段优先（默认排序已满足：无 --only_val 时先 train 还是 val？这里统一 val 优先以尽早解锁 E4）
    units.sort(key=lambda u: (not u[4], u[0]))
    if args.limit:
        units = units[:args.limit]
    print(f"units to process: {len(units)} (val={sum(1 for u in units if u[4])})")

    done = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        futs = [ex.submit(process_unit, u) for u in units]
        for fut in tqdm(as_completed(futs), total=len(futs)):
            seq, serial, clip, status = fut.result()
            if status.startswith("error"):
                print(f"[{status}] {seq}/{serial}/{clip}")
            done += 1
    print(f"done: {done}")


if __name__ == "__main__":
    main()
