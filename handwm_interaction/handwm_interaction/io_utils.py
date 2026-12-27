"""Small file helpers shared by the stages."""
import json
import os
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image


def write_json(path, value):
    """Atomic strict-JSON write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    tmp = path.with_name(f'.{path.name}.{uuid4().hex}')
    try:
        tmp.write_text(payload, encoding='utf-8')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_mask(path):
    """8-bit mask PNG -> bool array."""
    return np.asarray(Image.open(path).convert('L')) > 0


def save_mask(path, mask):
    Image.fromarray(mask.astype(np.uint8)*255).save(path)


def require_stage(folder, stage):
    """Downstream stages only accept the outputs of a successful upstream run."""
    status = Path(folder)/'status.json'
    if not status.is_file() or not json.loads(status.read_text())['ok']:
        raise SystemExit(f'the {stage} stage has not completed successfully ({folder}); run it first')


def _is_inside(path, folder):
    """Whether deleting the contents of `folder` could remove `path`."""
    return (Path(os.path.abspath(path)).is_relative_to(os.path.abspath(folder))
            or Path(path).resolve().is_relative_to(Path(folder).resolve()))


def run_stage(folder, settings, overwrite, work, inputs=()):
    """Resumable stage: skip if `folder` already holds a successful run with the
    same settings; refuse to mix settings unless overwrite is set.

    A redo (overwrite, or after a failure) first empties `folder`, so that no
    output of an earlier run survives. Only a folder carrying this pipeline's
    status.json is emptied, and never one holding any of `inputs`."""
    folder = Path(folder)
    status = folder/'status.json'
    settings = json.loads(json.dumps(settings))
    if status.is_file() and not overwrite:
        previous = json.loads(status.read_text())
        if previous['ok']:
            if previous['settings'] != settings:
                raise SystemExit(f'{folder} holds results for different settings; pass --overwrite to redo it')
            print(f'already complete: {folder}', flush=True)
            return
    stale = [p for p in folder.iterdir() if p != status] if folder.is_dir() else []
    if stale:
        if folder.is_symlink() or not status.is_file():
            raise SystemExit(f'{folder} is a link or was not written by this pipeline; '
                             'remove it or choose another --out')
        used = [str(p) for p in inputs if _is_inside(p, folder)]
        if used:
            raise SystemExit(f'{folder} would be emptied but holds the input(s) {used}; copy them elsewhere first')
    folder.mkdir(parents=True, exist_ok=True)
    write_json(status, dict(ok=False, settings=settings))     # invalid before anything is removed
    for path in stale:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    work(folder)
    write_json(status, dict(ok=True, settings=settings))
    print(f'done: {folder}', flush=True)
