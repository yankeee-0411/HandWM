# Third-party components

This repository bundles or wraps the following third-party components, which
remain under their upstream licenses (files under the respective directories):

| Component | Upstream | License | In this release |
|---|---|---|---|
| PAM (CVPR 2026) | github.com/GasaiYU/PAM | Apache-2.0 | the `handwm/` directory is a fork of the PAM codebase |
| CogVideoX (THUDM) | github.com/THUDM/CogVideoX | code Apache-2.0; 5B weights under the CogVideoX License | base model weights (external download); also contained in the released HandWM checkpoints |
| SpatialTracker (SpaTracker) | github.com/islam053/spatialtracker | upstream license (per file headers) | vendored under `handwm/models/spatracker/` |
| DepthCrafter (Tencent) | github.com/Tencent/DepthCrafter | upstream license (`handwm/external/DepthCrafter/LICENSE`) | vendored under `handwm/external/DepthCrafter/` |
| RealVDeblur (OpenImagingLab) | github.com/OpenImagingLab/RealVDeblur | upstream license | `RealVDeblur/` (fork of the official repo + our DexYCB wrappers) |
| HaMeR (G. Pavlakos et al.) | github.com/geopavlakos/hamer | MIT | `hamer/` (fork of the official repo + a headless-renderer patch) |
| Hand2World / EgoHOI | github.com/NTUYWANG103/Hand2World · github.com/phai-lab/EgoHOI | upstream licenses | **not vendored**; `airgrab_probes/` ships only our perturbation scripts and sample outputs |
| TRELLIS.2 (Microsoft) | github.com/microsoft/TRELLIS.2 · HF microsoft/TRELLIS.2-4B | upstream licenses | **not vendored**; used by `handwm_interaction/` (clone + set `trellis2_repo` in the paths file) |
| WiLoR (R. Potamias et al.) + WiLoR-mini | github.com/rolpotamias/WiLoR · github.com/warmshao/WiLoR-mini | WiLoR weights CC BY-NC-ND | **not vendored**; installed into the `wilor` environment of `handwm_interaction/` |
| Grounding DINO / SAM 2.1 / DINOv3 | HF IDEA-Research/grounding-dino-base · facebook/sam2.1-hiera-large · facebook/dinov3-vitl16-pretrain-lvd1689m (gated) | upstream licenses | external downloads for `handwm_interaction/` |
| MANO model files | mano.is.tue.mpg.de | research license (no redistribution) | **not bundled**; users register and download |

Datasets (DexYCB, OakInk-v2, EgoDex, YCB, ARCTIC, HOT3D) are covered by their
own release terms and are downloaded separately; only small demo/figure-source
sample clips are bundled (following the precedent of the upstream PAM demo
resources).
