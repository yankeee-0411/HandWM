#!/usr/bin/env bash
# P0: object_repair mesh 解压（已解压则跳过）。
# 产物: data/OakInk-v2_extracted/object_repair_dir/object_repair/align_ds/
set -e
TAR=data/OakInk-v2/object_repair.tar
DEST=data/OakInk-v2_extracted/object_repair_dir
TARGET=$DEST/object_repair/align_ds
if [ -d "$TARGET" ] && [ -n "$(ls -A "$TARGET" 2>/dev/null)" ]; then
  echo "已解压，跳过: $TARGET ($(ls "$TARGET" | wc -l) 个物体)"
  exit 0
fi
mkdir -p "$DEST"
tar -xf "$TAR" -C "$DEST"
echo "解压完成: $(ls "$TARGET" | wc -l) 个物体目录"
