"""One-shot validator for the training/inference filelists.

Checks a filelist directory (e.g.
`data/dexycb_train_latents_deblur_orig/train_filelist/`) before handing it to
training, so path or arity mistakes fail in seconds instead of at the first
training batch:

1. every `*.txt` column has the same number of (non-empty) lines;
2. every referenced file exists — entries may be absolute (the convention of
   the released generators, e.g. `gen_mixed_deblur_filelists.py`) or relative
   to `--data_root`, resolved exactly like `training/dataset.py`
   (`resolve_filelist_entry`);
3. with `--load_tensors` semantics (default for the correspondence trainers),
   the `prompts.txt` column must hold prompt-embed `.pt` paths — a plain text
   prompt in that column is almost always the "text filelist reused for
   tensor training" mistake and would previously die at the first batch with
   `FileNotFoundError: 'prompt_embeds/<uuid>.pt'`;
4. warn when a column mixes absolute and relative entries (legal but usually
   accidental).

Usage (from `handwm/`):

    python appearance_gen/utils/validate_filelist.py \
        --filelist_dir data/dexycb_train_latents_deblur_orig/train_filelist

    # validate the filelists of a prepared val set, against a specific data_root:
    python appearance_gen/utils/validate_filelist.py \
        --filelist_dir data/dexycb_val_filelist --data_root . --mode infer

`--mode infer` skips the prompts-column `.pt` check (for inference filelists
the prompts column holds plain text).
"""
import argparse
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(current_dir, "..", "..")))

from training.dataset import resolve_filelist_entry  # noqa: E402

TENSOR_PROMPT_COLUMNS = {"prompts.txt"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--filelist_dir", required=True,
                    help="directory holding the <column>.txt files")
    ap.add_argument("--data_root", default=".",
                    help="base for data_root-relative entries (default: CWD)")
    ap.add_argument("--mode", choices=["train", "infer"], default="train",
                    help="train: prompts.txt must be prompt-embed paths (.pt); "
                         "infer: prompts.txt is plain text (default: train)")
    args = ap.parse_args()

    fl_dir = args.filelist_dir
    if not os.path.isdir(fl_dir):
        print(f"[error] filelist dir does not exist: {fl_dir}")
        return 1

    columns = sorted(f for f in os.listdir(fl_dir) if f.endswith(".txt"))
    if not columns:
        print(f"[error] no .txt columns found in {fl_dir}")
        return 1

    errors = 0
    warnings = 0
    lengths = {}
    for col in columns:
        path = os.path.join(fl_dir, col)
        with open(path, "r") as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]
        lengths[col] = len(lines)
        n_abs = sum(1 for ln in lines if os.path.isabs(ln))
        if lines and n_abs not in (0, len(lines)):
            print(f"[warn] {col}: mixes {n_abs} absolute and {len(lines) - n_abs} "
                  f"relative entries (legal but usually accidental)")
            warnings += 1

    ref_len = max(lengths.values())
    for col, n in sorted(lengths.items()):
        if n != ref_len:
            print(f"[error] column length mismatch: {col} has {n} lines, "
                  f"others have {ref_len}")
            errors += 1

    for col in columns:
        if args.mode == "infer" and col in TENSOR_PROMPT_COLUMNS:
            continue  # plain-text prompts, nothing to resolve
        path = os.path.join(fl_dir, col)
        with open(path, "r") as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]
        for i, ln in enumerate(lines):
            if col in TENSOR_PROMPT_COLUMNS and args.mode == "train" and not ln.endswith(".pt"):
                print(f"[error] {col} line {i + 1}: not a prompt-embed path "
                      f"(--load_tensors reads this column as a .pt path): "
                      f"'{ln[:80]}'")
                errors += 1
                continue
            try:
                resolve_filelist_entry(args.data_root, ln, col)
            except FileNotFoundError as e:
                print(f"[error] {col} line {i + 1}: {e}")
                errors += 1

    n_files = sum(lengths.values())
    print(f"\nchecked {len(columns)} columns / {n_files} entries from {fl_dir}: "
          f"{errors} error(s), {warnings} warning(s)")
    if errors:
        print("FAILED")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
