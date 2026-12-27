#!/usr/bin/env bash
# P2: LLaVA-NeXT(mistral-7b) 视频 caption（与 PAM DexYCB 同工具 description_extract.py 同口径）。
# 每视频旁写 descriptions.json；脚本末尾收集为 oakink2_prompt.jsonl
# （{"video_path": "data/oakink2_clips/{rel}/video.mp4", "response": ...}，filelist 生成器的约定格式）。
# 用法: bash scripts/oakink2/run_caption_oakink2.sh [NUM_GPUS] [ONLY_VAL] [LIMIT]
set -e
NUM_GPUS=${1:-1}
ONLY_VAL=${2:-1}
LIMIT=${3:-0}
PYTHON=${PYTHON:-python3}

cd "$(dirname "$0")/../.."
mkdir -p logs data/oakink2_captions

# 生成视频清单（clips 产物；val 段优先由 clips_gen 的输出顺序保证——这里按 val 在前排）
$PYTHON - <<'EOF'
import json, os, sys
sys.path.insert(0, "appearance_gen/utils")
from oakink2_clips_gen import parse_units
rows, done = [], 0
units = parse_units()
units.sort(key=lambda u: (not u[4], u[0]))
for u in units:
    rel = "{}/{}/{}".format(u[1], u[2], u[3])
    mp4 = "data/oakink2_clips/{}/video.mp4".format(rel)
    if not os.path.exists(mp4):
        continue
    if os.path.exists(mp4.replace("video.mp4", "descriptions.json")):
        done += 1
        continue
    rows.append(mp4)
open("data/oakink2_captions/caption_filelist.txt", "w").write("\n".join(rows) + "\n")
print(f"filelist: 待处理 {len(rows)}，已完成 {done}")
EOF

CAP_LIST=data/oakink2_captions/caption_filelist.txt
if [ "$LIMIT" != "0" ]; then
  head -n "$LIMIT" "$CAP_LIST" > "${CAP_LIST}.tmp" && mv "${CAP_LIST}.tmp" "${CAP_LIST}.smoke"
  CAP_LIST="${CAP_LIST}.smoke"
fi
$PYTHON appearance_gen/utils/description_extract.py --filelist "$CAP_LIST" --num_gpus "$NUM_GPUS" 2>&1 | tee logs/caption_oakink2.log

# 收集 -> oakink2_prompt.jsonl（跳过缺 descriptions.json 的视频）
$PYTHON - <<'EOF'
import glob, json, os
out = open("oakink2_prompt.jsonl", "w")
n = 0
for djson in sorted(glob.glob("data/oakink2_clips/*/*/*/descriptions.json")):
    mp4 = djson.replace("descriptions.json", "video.mp4")
    try:
        d = json.load(open(djson))
    except Exception:
        continue
    # descriptions.json: {video_path(集群绝对路径): caption}，单键
    for _, response in d.items():
        out.write(json.dumps({"video_path": mp4, "response": response}) + "\n")
        n += 1
        break
out.close()
print("collected", n, "->", "oakink2_prompt.jsonl")
EOF
