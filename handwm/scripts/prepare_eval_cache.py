"""Verify / prefetch evaluation-critical weights (size + SHA-256 manifest).

Everything a metric driver loads through `from_pretrained` gets diffusers' own
integrity handling, but the weights below are loaded by hand (or fetched at
first use) and previously had **no published checksums** — a truncated file
surfaced much later as an opaque error such as `PytorchStreamReader failed
reading zip archive`. This script pins the expected size + SHA-256 of each and
can fetch what is missing.

Covered weights (paths relative to `handwm/`):

- `ckpts/eval_cache/cdfvd/i3d_pretrained_400.pt` — I3D features for FVD
  (cd-fvd). When absent, cd-fvd auto-downloads from
  `github.com/songweige/TATS/raw/...`, which is slow or blocked on some
  networks; prefetch it here instead.
- `ckpts/eval_cache/torch_hub/hub/checkpoints/alexnet-owt-7be5be79.pth` —
  LPIPS backbone. torchvision fetches it from `download.pytorch.org` on the
  first metric run into `$TORCH_HOME/hub/checkpoints/`
  (`scripts/dexycb/run_eval_dexycb_val.sh` sets `TORCH_HOME=ckpts/eval_cache/torch_hub`).
- `ckpts/CogVideoX-5b-I2V/` — the base model (HF `zai-org/CogVideoX-5b-I2V`,
  formerly `THUDM/...`). The transformer folder is sharded; a missing
  `transformer/diffusion_pytorch_model.safetensors.index.json` makes diffusers
  fail with the confusing `no file named diffusion_pytorch_model.safetensors
  found in directory ckpts/CogVideoX-5b-I2V`. The manifest below catches that
  before a training/inference run does.

Usage (from `handwm/`):

    python scripts/prepare_eval_cache.py              # verify; list missing/broken
    python scripts/prepare_eval_cache.py --fetch      # download missing files
    python scripts/prepare_eval_cache.py --base-dir /path/to/handwm

Environment:
    HF_ENDPOINT          alternate HF endpoint for the base model files
                         (e.g. https://hf-mirror.com; default https://huggingface.co)
    EVAL_MIRROR_PREFIX   string prefixed to every non-HF URL before download
                         (e.g. a gh-proxy mirror for the GitHub-hosted I3D file)

Checksums were computed from the packaging copy of the weights (the same files
the recorded paper numbers were produced with). `pt_inception-2015-12-05-6726825d.pth`
(FID_hand) is intentionally not listed: place it manually per REPRODUCE.md §1.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request

DEFAULT_HF_ENDPOINT = "https://huggingface.co"

# --- small, individually-addressed eval weights ------------------------------
SMALL_MANIFEST = [
    {
        "path": "ckpts/eval_cache/cdfvd/i3d_pretrained_400.pt",
        "size": 50939526,
        "sha256": "55095f049e706479d48e221adcdb145b2b9dc930ba28b081ed72367ffaa32343",
        "url": "https://github.com/songweige/TATS/raw/main/tats/fvd/i3d_pretrained_400.pt",
        "note": "FVD I3D (cd-fvd)",
    },
    {
        "path": "ckpts/eval_cache/torch_hub/hub/checkpoints/alexnet-owt-7be5be79.pth",
        "size": 244408911,
        "sha256": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
        "url": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
        "note": "LPIPS backbone (torchvision hub cache)",
    },
]

# --- base model: expected file list of zai-org/CogVideoX-5b-I2V ---------------
# README.md is the upstream model card (its content can change upstream); it is
# listed for completeness but marked informational=True (not counted as a
# failure when it differs).
COGVIDEOX_BASE = "ckpts/CogVideoX-5b-I2V"
COGVIDEOX_REPO = "zai-org/CogVideoX-5b-I2V"
COGVIDEOX_MANIFEST = {
    "model_index.json": (
        423, "dc7e10203a3d10307e19d35026fd8d52b78fe52c0b0d770fe710e17441affd29", False),
    "README.md": (
        12139, "42844f7f7bd984c72ae6721962b7e4c6e4aaa967e29c6695ecc048b7ff632887", True),
    "scheduler/scheduler_config.json": (
        482, "247ecd6635dae7bf889a7ec69ba951c44d746cb4edef13b9c3b1b16bfeeedba5", False),
    "text_encoder/config.json": (
        782, "fd42789863fc8c15b592f0ff1aec684cf5d7aaabcdce50f43a447aeaac2491e3", False),
    "text_encoder/model-00001-of-00002.safetensors": (
        4994582224, "9162b8ae9152e7a8e3bbebc535c8692783f50aec8cd3bb8ef6a751c432dd6392", False),
    "text_encoder/model-00002-of-00002.safetensors": (
        4530066360, "d3edef29693d52402b1cc7c362f031e052f2e9482ed0c765c6351950434349b0", False),
    "text_encoder/model.safetensors.index.json": (
        19885, "3bacec0f0cf392399d4a385908f67dd73df99c9e9cfee669f148858ba9fbdb0a", False),
    "tokenizer/added_tokens.json": (
        2593, "ea5a91a3234f66ea642c8e672d67f0f493759a9bee6910ae304ea9b9492118b5", False),
    "tokenizer/special_tokens_map.json": (
        2543, "7a1985a994c41886db38c719d2a3d2f40606663cc19d7c5d6a85d349320e06d2", False),
    "tokenizer/spiece.model": (
        791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86", False),
    "tokenizer/tokenizer_config.json": (
        20617, "9c4f8a92630f7c6cc082831b291d6f46f18455d69d1a2a52c9b5f5303ab01469", False),
    "transformer/config.json": (
        802, "c99b9c27aba51f362f6195652eedb2576fa6cc5b9fceaedc00028a4a1679f1d2", False),
    "transformer/diffusion_pytorch_model-00001-of-00003.safetensors": (
        4992465072, "f2e3060199c34a0d18892a19d687455f938b0ac3d2ea7d48f37cb4090e141965", False),
    "transformer/diffusion_pytorch_model-00002-of-00003.safetensors": (
        4985800640, "1e8d0c62d366b0d9cc3476d2b21ca54afbecea154d54d923da120b2ec174c7e7", False),
    "transformer/diffusion_pytorch_model-00003-of-00003.safetensors": (
        1272025856, "da91a0051da3f39caf10944b7c9aa66b14ddeffb37a25b087c49fc1692c1a361", False),
    "transformer/diffusion_pytorch_model.safetensors.index.json": (
        103161, "ebf7640e8e1f2cb6610b04bf7de1ffea8a890e2c75fc3ab351d11b17ccf05d34", False),
    "vae/config.json": (
        872, "fe8805ed9e30af09fecf04f870a2f11391cea21ddf1446fe22ba220fa4538238", False),
    "vae/diffusion_pytorch_model.safetensors": (
        862388596, "a410e48d988c8224cef392b68db0654485cfd41f345f4a3a81d3e6b765bb995e", False),
}


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_entry(base_dir, relpath, size, sha256, informational=False):
    """Return (status, message). status in {'ok', 'missing', 'bad_size', 'bad_hash'}."""
    p = os.path.join(base_dir, relpath)
    if not os.path.exists(p):
        return "missing", ""
    actual = os.path.getsize(p)
    if actual != size:
        return "bad_size", f"size {actual} != expected {size}"
    actual = sha256_of(p)
    if actual != sha256:
        return "bad_hash", f"sha256 {actual[:12]}... != expected {sha256[:12]}..."
    return "ok", ""


def fetch_file(url, dest):
    prefix = os.environ.get("EVAL_MIRROR_PREFIX", "")
    if prefix and not url.startswith(DEFAULT_HF_ENDPOINT):
        url = prefix + url
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    partial = dest + ".part"
    if shutil.which("aria2c"):
        cmd = ["aria2c", "-x", "16", "-s", "16", "--allow-overwrite=true",
               "-d", os.path.dirname(dest) or ".", "-o", os.path.basename(dest), url]
        print(f"  fetch (aria2c): {url}")
        subprocess.check_call(cmd)
    else:
        print(f"  fetch (urllib): {url}")
        with urllib.request.urlopen(url) as r, open(partial, "wb") as f:
            done = 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                done += len(b)
                if done % (200 << 20) < (1 << 20):
                    print(f"    {done/1e9:.2f} GB")
        os.replace(partial, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="handwm/ directory holding ckpts/ (default: the repo this script ships in)")
    ap.add_argument("--fetch", action="store_true",
                    help="download missing files (hash-mismatched files must be deleted manually)")
    args = ap.parse_args()
    base = os.path.abspath(args.base_dir)
    print(f"base dir: {base}")

    bad = []
    missing = []

    for e in SMALL_MANIFEST:
        status, msg = check_entry(base, e["path"], e["size"], e["sha256"])
        line = f"[{status.upper():8s}] {e['path']} ({e['note']})"
        if msg:
            line += f" — {msg}"
        print(line)
        if status == "ok":
            continue
        (missing if status == "missing" else bad).append((e["path"], e))

    hf_endpoint = os.environ.get("HF_ENDPOINT", DEFAULT_HF_ENDPOINT).rstrip("/")
    for rel, (size, sha256, informational) in COGVIDEOX_MANIFEST.items():
        relpath = f"{COGVIDEOX_BASE}/{rel}"
        status, msg = check_entry(base, relpath, size, sha256)
        tag = "info-only" if informational else status.upper()
        line = f"[{tag:8s}] {relpath}"
        if msg:
            line += f" — {msg}"
        print(line)
        if status == "ok" or informational:
            continue
        (missing if status == "missing" else bad).append(
            (relpath, {"url": f"{hf_endpoint}/{COGVIDEOX_REPO}/resolve/main/{rel}",
                       "size": size, "sha256": sha256}))

    if bad:
        print("\nHASH/SIZE MISMATCH — delete the files above and re-run with --fetch.")
        return 1
    if missing:
        print(f"\n{len(missing)} file(s) missing.")
        if args.fetch:
            for relpath, e in missing:
                fetch_file(e["url"], os.path.join(base, relpath))
                status, msg = check_entry(base, relpath, e["size"], e["sha256"])
                if status != "ok":
                    print(f"  [FAILED   ] {relpath} — downloaded but verification failed: {msg}")
                    return 1
                print(f"  [OK       ] {relpath}")
            print("\nAll files fetched and verified.")
        else:
            print("Re-run with --fetch to download them.")
        return 1 if not args.fetch else 0

    print("\nAll manifest weights present and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
