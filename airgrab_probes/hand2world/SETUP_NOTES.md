# Setup notes (checkpoint assembly)

The official Google Drive release folder
([1J37kycnFz8jvkyN0Wkm9vrsXmHjqBms-](https://drive.google.com/drive/folders/1J37kycnFz8jvkyN0Wkm9vrsXmHjqBms-))
ships only the small files. The big base-model weights are **not** in it
(this is open GitHub issue #4). The directory below was assembled 2026-11-18
and both `predict.py` modes verified working.

## Final layout

```
checkpoints/
├── V_0.9/
│   ├── bidirectional.safetensors      # from Drive
│   ├── ar_stage3_dmd.safetensors      # from Drive
│   ├── lighttaew2_2.safetensors       # from Drive
│   └── Wan2.2-Fun-5B-Control/         # assembled, see below
│       ├── config.json                # Hand2World's OWN config from Drive (in_dim=144, add_control_adapter=true)
│       ├── configuration.json         # from Drive
│       ├── diffusion_pytorch_model.safetensors       # alibaba-pai base + spliced control_adapter
│       ├── diffusion_pytorch_model.safetensors.orig_148ch  # pristine alibaba-pai backup
│       ├── Wan2.2_VAE.pth                            # alibaba-pai
│       ├── models_t5_umt5-xxl-enc-bf16.pth           # alibaba-pai
│       └── google/umt5-xxl/                          # tokenizer (alibaba-pai == Drive)
└── wilor/                             # closed-loop demo server only (mano_data + detector.pt from Drive,
                                       # wilor_final.ckpt from HF rolpotamias/WiLoR)
```

## Assembly steps

1. `huggingface_hub.snapshot_download('alibaba-pai/Wan2.2-Fun-5B-Control', local_dir='checkpoints/V_0.9/Wan2.2-Fun-5B-Control')`
   — provides the 148ch transformer, `Wan2.2_VAE.pth`, T5 encoder, tokenizer.
2. Download `diffusion_pytorch_model.safetensors` from
   `alibaba-pai/Wan2.2-Fun-5B-Control-Camera` and splice its 6 `control_adapter.*`
   keys into the base `diffusion_pytorch_model.safetensors` (shapes match
   Hand2World's config exactly: `SimpleAdapter(24 -> 3072, downscale 16)`).
   The base file then loads with `missing keys: 0; unexpected keys: 0`.
3. Overwrite `config.json` with Hand2World's Drive copy (adds
   `add_control_adapter/in_dim_control_adapter/downscale_factor_control_adapter`,
   `in_dim` 148→144). The loader's `_remap_patch_embedding` converts the
   148ch→144ch at load time (drops the 4ch inpaint mask at [96:100]).

## Environment

- conda env `hand2world` (see upstream `requirements.txt`). On the machine used
  for the paper's probe (Blackwell sm_120), the env's torch 2.7.0+cu126 could
  not execute kernels on these GPUs — run the env's python WITHOUT
  `-s`/`PYTHONNOUSERSITE` so a user-site torch 2.7.1+cu128 is used instead.
  On other GPU generations a matching cuXX wheel installed in the env works
  directly.
- Extra pip installs done for this repo: `PyOpenGL` (nvdiffrast), `yacs`,
  `timm` (WiLoR bundle imports; only needed for the closed-loop demo server).
- Outbound downloads need `export HTTP_PROXY=... HTTPS_PROXY=...`
  (see README section below) and `HF_HUB_DISABLE_XET=1`.

## Verified runs (outputs in `outputs_our_run/`)

- `python predict.py --json_path examples/ar.json --save_path outputs_our_run`
  → phone_use_ar.mp4, waffleiron_use_ar.mp4 (161 frames each, 4-step DMD AR)
- `python predict.py --json_path examples/bidirectional.json --mode bidirectional --save_path outputs_our_run`
  → 3 items, 81 frames each (50-step + TeaCache)
- Do NOT pass `--save_path outputs` without `--overwrite`: the repo ships the
  authors' reference mp4s in `outputs/` and predict.py skips existing files.
