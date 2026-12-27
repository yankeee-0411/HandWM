# Explicit hand-object interaction dynamics

This package turns one initial RGB-D observation `I0` and a set of hand controls
`A_1:T` into a simulated 3D hand-object state trajectory `S_1:T`:

```
I0 --> object mask --> object mesh --> metric scale + initial pose P0 --+
                                                                       +--> S0 --> MuJoCo --> S_1:T
I0 and the following frames --> MANO shape + hand reference trajectory-+
```

It implements the paper's Sec. 3.2, *Explicit Hand-Object Interaction Dynamics*.
In the simulator-to-observation experiment (Fig. 5) the states produced here are
the input of the observation model. The observation model, the PASC
rasterisation of the states and the figure compositing are **not** part of this
package.

A state `S_t = {H_t, O_t}` is the MANO hand (shape `beta`, finger articulation,
wrist pose) and the object (mesh and 6-DoF pose). The object is a free rigid
body moved only by contact and gravity: it is never posed, attached to the hand
or pushed by an external force.

## Paper step to code

| Paper step | Code (`handwm_interaction/`) | Script |
|---|---|---|
| Object segmentation: Grounding DINO box, SAM 2 mask | `object_geometry/segmentation.py`: `Segmenter`, `segment_frame` | `scripts/segment_object.py` |
| Textured mesh with TRELLIS.2 | `object_geometry/trellis2.py`: `load_pipeline`, `generate_mesh` | `scripts/reconstruct_mesh.py` |
| Back-projection, trimmed similarity ICP, scale and `P0` | `object_geometry/registration.py`: `backproject_masked_depth`, `coarse_align`, `refine_similarity_icp`, `estimate_pose` | `scripts/register_object.py` |
| (Extension, not in the paper) support-aware registration | `object_geometry/support_registration.py`: `search_supported_pose` | `register_object.py` with `registration.support_aware: true` |
| CoACD decomposition, catalog mass | `sim/object_model.py`, `data/ycb.py` | called by `scripts/simulate.py` |
| WiLoR estimate, translation re-fit to 2D keypoints | `hand_pose/wilor.py`: `predict_frame`; `hand_pose/geometry.py`: `fit_translation` | `scripts/estimate_hand.py` |
| World coordinates, shared median `beta`, reference trajectory | `hand_pose/trajectory.py` | `scripts/estimate_hand.py` |
| Articulated hand from the MANO skeleton | `sim/hand_model.py`, `hand_pose/mano.py` | called by `scripts/simulate.py` |
| Table slab from background depth | `sim/table.py`: `depth_support` | " |
| Scene assembly, contact settings | `sim/scene.py`: `build_scene` | " |
| Force-limited PD tracking | `sim/controller.py`; `sim/reference.py`: `HandTrajectory` | " |
| Contact-consistent fit, pregrasp, static-support LP | `sim/contact_fit.py` | " |
| Controls: reference replay, approach-closure-lift | `sim/controls.py`: `replay_plan`, `replan_plan` | " |
| Integration, 5 ms records, outcome metrics | `sim/rollout.py`, `sim/metrics.py` | " |
| Conversion of states back to MANO | `sim/export.py` | " |

## Layout

```
configs/          paths.example.yaml (machine paths), one YAML per sequence
handwm_interaction/
  data/             DexYCB and YCB conventions and loaders
  object_geometry/  segmentation, TRELLIS.2, registration
  hand_pose/        WiLoR, MANO layer, reference trajectory
  sim/              MuJoCo models, controls, rollout, export
  stages.py         input/output and resume logic of each stage
  config.py         sequence defaults
requirements/     one file per environment
scripts/          one command-line entry per stage, and run_pipeline.py
tests/
```

Run the scripts from anywhere; they locate the package relative to their own
path. Nothing needs to be installed with pip.

## Installation

The stages have incompatible dependencies, so three Python 3.10 environments are
used. Development and testing were done on Linux with NVIDIA GPUs (RTX 4090).

| Environment | Stages | Requirements |
|---|---|---|
| `sim` | dataset-label masks, registration, simulation, tests | `requirements/sim.txt` |
| `trellis2` | Grounding DINO + SAM 2 segmentation, TRELLIS.2 mesh | `requirements/trellis2.txt` |
| `wilor` | hand estimation | `requirements/wilor.txt` |

### sim

```bash
conda create -n handwm-sim python=3.10 && conda activate handwm-sim
pip install numpy==1.23.5 torch==2.14.0
pip install chumpy==0.70 --no-build-isolation   # needed to unpickle MANO_RIGHT.pkl
pip install -r requirements/sim.txt
```

`chumpy` requires `numpy<1.24`. Offscreen rendering on a headless machine uses
EGL (`MUJOCO_GL=egl`, set by `scripts/simulate.py` when there is no display;
`osmesa` also works).

### trellis2

Follow the setup of the [TRELLIS.2 repository](https://github.com/microsoft/TRELLIS.2)
(clone it and set `trellis2_repo` in the paths file). The environment used here:

1. `pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124`
2. A CUDA toolkit matching torch for compiling the extensions, e.g.
   `conda install -c pkgs/main cuda-toolkit=12.4.1`, with `CUDA_HOME` set to the
   environment prefix.
3. `pip install -r requirements/trellis2.txt`
4. xformers as attention backend instead of flash-attn:
   `pip install xformers==0.0.29.post3 --no-binary xformers --no-build-isolation`
5. The CUDA extensions, as in TRELLIS.2's `setup.sh`: nvdiffrast, nvdiffrec,
   CuMesh, FlexGEMM and o-voxel. (`pillow` can replace `pillow-simd`.)

`ATTN_BACKEND=xformers` and `SPCONV_ALGO=native` are set by default by the mesh
stage. TRELLIS.2 also loads a gated Hugging Face model,
`facebook/dinov3-vitl16-pretrain-lvd1689m`: request access and log in (or set
`HF_TOKEN`). Its background-removal model is not needed and is stubbed out.
Avoid unpinned `--force-reinstall` commands, which can upgrade torch and break
the compiled extensions.

### wilor

The order matters because several packages pull in numpy 2:

```bash
conda create -n handwm-wilor python=3.10 && conda activate handwm-wilor
pip install "numpy<1.24"
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install chumpy==0.70 --no-build-isolation
pip install -r requirements/wilor.txt
pip install "numpy<1.24" --force-reinstall --no-deps
pip install --no-deps git+https://github.com/warmshao/WiLoR-mini@ebec42f94c389070cdd7dda6fd1bf0b4a659c960
python -c "import numpy, torch, chumpy, smplx, ultralytics, cv2, roma, wilor_mini"
```

WiLoR-mini needs your licensed `MANO_RIGHT.pkl` in `pretrained_models/` below
its install directory. That folder does not exist after installation:

```bash
WILOR_DIR=$(python -c "import os, wilor_mini; print(os.path.dirname(wilor_mini.__file__))")
mkdir -p "$WILOR_DIR/pretrained_models"
cp /path/to/MANO_RIGHT.pkl "$WILOR_DIR/pretrained_models/"
```

WiLoR-mini downloads its checkpoints (about 2.5 GB) on first use; if a download
stalls, try `HF_HUB_DISABLE_XET=1`.

### What has been verified

- The full pipeline from images (predicted masks, TRELLIS.2, registration,
  WiLoR, replay simulation) was run on two sequences: one with default settings,
  one with `registration.support_aware: true`.
- `wilor`: the recipe was installed into a fresh environment. `sim` and
  `trellis2`: run in existing environments whose versions match the requirements
  files; these two recipes have not been replayed from scratch.
- Replan simulation was checked with precomputed stage outputs (Sequence 01
  inputs), where the can is lifted. In three replan attempts on sequences
  reconstructed from images with this package, the static force allocation was
  infeasible, so no successful from-image replan has been obtained with it.

## External data and models

Nothing below is included. Obtain each from its owner and follow its licence.

| Item | Used for | Notes |
|---|---|---|
| [MANO](https://mano.is.tue.mpg.de) `MANO_RIGHT.pkl` | hand model | registration required; non-commercial research licence of MPI-IS; do not redistribute |
| [DexYCB](https://dex-ycb.github.io) | RGB-D frames, calibration, object labels | see the dataset's licence (non-commercial) |
| [WiLoR](https://github.com/rolpotamias/WiLoR) weights, via [WiLoR-mini](https://github.com/warmshao/WiLoR-mini) | hand estimation | weights under CC BY-NC-ND |
| [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B) | mesh generation | check the licences of the model, its repository and its NVIDIA extensions |
| DINOv3 (`facebook/dinov3-vitl16-pretrain-lvd1689m`) | TRELLIS.2 image features | gated |
| `IDEA-Research/grounding-dino-base`, `facebook/sam2.1-hiera-large` | segmentation | downloaded from Hugging Face on first use |

Expected layout of `data_root` (and of `video_root`, which may be the same
directory):

```
data_root/
  mano_models/MANO_RIGHT.pkl
  calibration/
    intrinsics/<camera>_640x480.yml
    extrinsics_<id>/extrinsics.yml          # must contain the `apriltag` entry
  <subject>/<sequence>/
    meta.yml                                # ycb_ids, ycb_grasp_ind, serials, extrinsics, mano_calib, mano_sides
    <camera>/color_000000.jpg               # frame 0
    <camera>/aligned_depth_to_color_000000.png   # uint16, millimetres
    <camera>/labels_000000.npz              # only for segmentation.source: dexycb

video_root/<subject>/<sequence>/<camera>/
    color_NNNNNN.jpg, aligned_depth_to_color_NNNNNN.png, (labels_NNNNNN.npz)
```

Frame 0 of the depth, image and labels is read from `data_root`; later frames
from `video_root`. The hand stage reads the colour frames from `start_frame` on,
all from `video_root` (frame 0 too when `start_frame` is 0); they must be
numbered consecutively. Earlier frames are ignored, so `start_frame` also decides
which frames the shared `beta` is taken over: the median of all detections from
there on, including any after the point where the trajectory is cut. Sequences
with a left hand (`mano_sides`) are rejected.

## Quick start

```bash
cp configs/paths.example.yaml configs/paths.yaml    # then edit it
python scripts/run_pipeline.py --paths configs/paths.yaml --config configs/example_replay.yaml
```

This configuration was run end to end from the images: the simulated hand
reaches the box and moves it by about 2 cm but does not lift it. The configs of
the paper's two sequences are `configs/sequence01_can_lift.yaml` and
`configs/sequence03_box_lateral.yaml` (see "Relation to the paper's example
sequences").

Run `run_pipeline.py` with the `sim` environment's Python. It starts each stage
with the interpreter configured for it. A stage that already succeeded with the
same settings is skipped; a changed setting is reported and needs `--overwrite`
(which applies to the stages selected with `--stages`).

A stage accepts an earlier stage's outputs only if that run succeeded. Redoing a
stage (`--overwrite`, or a rerun after a failure) first empties its own output
folder, so copy elsewhere anything there that you want to keep. Inputs given with
`--mesh`, `--hand`, `--object`, `--object-mesh`, `--object-pose` or
`--background-mask` are never deleted and need no status record.

A minimal sequence file for another clip, which replays the estimated hand
trajectory:

```yaml
session: <subject>/<sequence>
simulation:
  control: replay
```

For an approach-closure-lift control, set `control: replan` and `grasp_frame` to
a frame in which the hand is closed on the object. All settings and their
defaults are listed in `handwm_interaction/config.py`.

## Stage by stage

All scripts take `--paths`, `--config`, optional `--out` (default
`<output_root>/<name>`) and `--overwrite`.

| Command (environment) | Writes to `<out>/` |
|---|---|
| `scripts/segment_object.py` (`trellis2`, or `sim` for dataset labels) | `segmentation/frameNNNNNN/`: `target_mask.png`, `background_mask.png`, `cutout.png`, `mask_preview.jpg`, `segmentation.json` |
| `scripts/reconstruct_mesh.py` (`trellis2`) | `mesh/mesh.glb`, `mesh_generation.json` |
| `scripts/register_object.py` (`sim`) | `registration/mesh_scaled.obj` (+ texture), `estimated_pose_y0.npy`, `pose_estimation_diagnostics.json` |
| `scripts/estimate_hand.py` (`wilor`) | `hand/pose_m_est.npy`, `betas_est.npy`, `hand_pose_diagnostics.json` |
| `scripts/simulate.py` (`sim`) | `simulation/`, `assets/` (generated MJCF) |

Extra options:

- `register_object.py --mesh FILE` registers a mesh from another generator (any
  format trimesh loads) instead of the TRELLIS.2 output. `run_pipeline.py --mesh`
  does the same and skips the mesh stage.
- `simulate.py --hand DIR --object DIR` use precomputed stage outputs;
  `--object-mesh`, `--object-pose` replace the metric mesh or the pose;
  `--background-mask` replaces the table mask; `--no-video` skips rendering.

The stages use two frames: the mask and cutout of `mesh_frame` give the shape,
and `start_frame` (the initial observation `I0`) gives scale, pose, table and the
first hand state. They are the same by default. Set them apart when the object
is better visible in an earlier frame than the first one with a visible hand.

### Simulation outputs

| File | Content |
|---|---|
| `states.npz` | `qpos` (T, nq), `time`, `target` (grasp or last reference qpos), `up`, `initial_object` |
| `sim_object_trajectory.npz` | `time`, `traj` (T+1, 7) = `x y z qw qx qy qz` |
| `hand_sim_trajectory.npz` | `time`, `pose_m` and `target_pose_m` (T+1, 51), `full_joint_axis_angle` (T+1, 45), `betas` |
| `summary.json` | settings, contact, drift, lift and hold metrics |
| `contacts.jsonl` | per record: object pose and velocity, wrist pose, contact points and forces |
| `pose_fit.json`, `pregrasp_fit.json`, `allocation.json` | replan only: fit and LP records |
| `render.mp4`, `video_frame_times.npy` | view of the estimation camera, about 30 fps |
| `approach_reference.npz`, `input_provenance.json`, others | controller knots, inputs, initial state |

States are recorded after the first integration step and then every 5 ms, that
is at `t = dt + k * 5 ms` (0.1, 5.1, 10.1 ms, ...), not at multiples of 5 ms; use
the `time` arrays. The two trajectory files additionally have the initial state at
`t = 0` as their first row.

## Formats and conventions

- **Units**: metres, radians, seconds, newtons; depth PNGs in millimetres.
- **World frame**: the DexYCB calibration's master-camera frame. It is not gravity
  aligned; "up" is the normal of the `apriltag` calibration entry.
- **Object pose files** (`estimated_pose_y0.npy`, `object_initial_pose_y.npy`):
  `qx qy qz qw x y z` (scalar-last, DexYCB `pose_y`). The pose maps the scaled mesh
  into the world frame.
- **MuJoCo state and trajectory exports**: scalar-first quaternions.
- **MANO `pose_m`** (51): global rotation as axis-angle (3), MANO PCA coefficients
  (45), translation (3). Joint rotations are `coefficients @ components +
  hand_mean`. The translation is **not** the wrist position: the wrist is at
  `rest_wrist(beta) + translation`. Right hand only.
- **`qpos`**: wrist free joint (`x y z qw qx qy qz`), 15 finger ball joints
  (`qw qx qy qz` each, in the order of `hand_pose/mano.py: FINGER_JOINT_NAMES[1:]`),
  then the object free joint.

## Key parameters

The first four rows are values stated in the paper; the others are settings of
the experiments or of this implementation.

| Parameter | Default | Where |
|---|---|---|
| Integration step / record interval | 0.1 ms / 5 ms | `simulation.dt`, `sim/rollout.py: RECORD_INTERVAL` |
| Friction coefficient (hand contacts and LP) | 1 | `simulation.friction` |
| Wrist force / wrist torque bound (norm) | 50 N / 3 N m | `sim/controller.py` |
| Finger joint torque bound (norm) | 0.6 N m | `simulation.finger_torque` |
| PD gains, wrist translation / rotation / fingers | kp 2500 / 15 / 0.3, kd 100 / 1.5 / 0.03 | `sim/controller.py` |
| Hand contact time constant | 4 ms | `simulation.contact_timeconst` |
| Grasp fit bounds (translation, rotation, search radius) | 0.05 m, 45 deg, 0.08 m | `simulation.fit_*` |
| Pregrasp fit bounds | 0.03 m, 30 deg, 0.025 m | `sim/contact_fit.py` defaults |
| Pregrasp fingertip clearance | 5 mm (20 mm in Sequence 01) | `simulation.pregrasp_clearance` |
| Approach / closure / hold / lift / final hold | 1.5 / 1.0 / 2.0 (+0.3 force ramp) / 1.2 / 2.0 s | `simulation.*` |
| ICP iterations, trim fraction, mesh samples | 50, 10 %, 25 000 | `object_geometry/registration.py` |
| TRELLIS.2 seed, face budget | 1, 100 000 (1 000 000 in Sequence 01) | `mesh.*` |
| Hand detector confidence | 0.3 | `hand_pose/wilor.py` |

## Implementation details beyond the paper text

- **Torque bounds** are enforced per component at `limit / sqrt(3)`, which
  guarantees the stated norm bound but is stricter than clipping the norm.
- **Grasp fit**: distal segments are the parts drawn into contact, but the
  optimisation moves the wrist and all finger joints to do so.
- **Feedforward** acts on all hand degrees of freedom: wrist force and torque as
  well as finger joint torques. It ramps up over `feedforward_ramp` and is scaled
  by `1 + a / 9.81` with the commanded vertical lift acceleration `a`. The linear
  program is computed for every replan; if it is infeasible the run stops with an
  error when `feedforward` is on.
- **Contact model**: elliptic friction cone, 5 no-slip iterations, `condim 6` for
  hand and object collision geoms. Hand self-collision is disabled.
- **Friction**: `simulation.friction` sets the sliding friction of the hand
  geoms, which take priority in their contacts, and is used by the linear
  program. Other geoms keep MuJoCo's default sliding friction (also 1), so the
  setting does not change object-table friction.
- **Detector prompts** are short descriptive phrases per object
  (`data/ycb.py: DETECTION_PROMPTS`), not the catalog names. The top three boxes
  per object are segmented and the best usable one is taken.
- **Reference trajectory**: up to 3 missed frames are interpolated; the clip is
  cut before a longer gap. The initial frame must have a detection.
- **Mass** comes from the object's YCB catalog entry; the density of the convex
  parts is scaled to match it.
- There is no check that the initial hand and object are free of
  interpenetration; initial contacts are recorded in `initial_contacts.json`.
- The rendered camera uses the calibrated vertical field of view and ignores the
  principal point.

## Relation to the paper's example sequences

| Paper | Config | Control |
|---|---|---|
| Sequence 01: the hand grasps and lifts the can | `configs/sequence01_can_lift.yaml` | replan, standoff waypoint, grasp frame 33, start frame 8, feedforward |
| Sequence 03: lateral approach, contact, no lift of the box | `configs/sequence03_box_lateral.yaml` | replan, lateral waypoint, grasp frame 33, no feedforward |

Running the default pipeline on these clips is **not expected to reproduce the
archived trajectories exactly**:

- Both archived runs took the object mask (and the background for the table) from
  the DexYCB labels, not from Grounding DINO + SAM 2. The two configs therefore
  set `segmentation.source: dexycb`.
- The Sequence 03 run used a TRELLIS (v1) mesh. Pass such a mesh with `--mesh`;
  this package only bundles TRELLIS.2. In the archived experiments, with a
  TRELLIS.2 shape and the pose registered to it, this box tipped over before the
  hand arrived (also with hand collisions disabled). The default pipeline may
  therefore give a different outcome, not just a slightly different trajectory.
- The Sequence 01 shape was generated from the frame 0 crop (`mesh_frame: 0`)
  and its scale and pose were taken at frame 8. The archived run got there in two
  steps (registration at frame 0, then re-registration of that scaled mesh at
  frame 8); the package registers the generated mesh at frame 8 directly. Its
  hand estimate of frame 8 was also computed separately from the later frames, so
  the shared `beta` here can differ slightly.
- Mesh generation and hand estimation depend on model versions and hardware.
- For Sequence 03 the run record is not available; the config holds the archived
  experiment settings for this variant.

With identical stage outputs as input, repeated simulations on the same machine
and software stack gave identical states in our checks.

## Known limitations

- **Object rotation.** A single partial depth view and an initialisation that
  assumes the longest mesh axis is vertical leave large rotation errors possible:
  yaw is unconstrained, and objects lying on their side are often registered
  upright. The quality gates test position residuals, not rotation. See the
  expected failure in `tests/test_registration.py`. The support-aware extension
  helps in some cases but is not part of the paper's method.
- **Mesh quality** depends on the crop; small, thin, occluded or concave objects
  can reconstruct poorly.
- **Plates under the object.** TRELLIS.2 can add a flat plate under the object
  (seen in 3 of the 4 sequences for which a mesh was generated in our check).
  The default registration does not remove it and may pass the residual gates
  with a wrong scale or position. Inspect `registration/mesh_scaled.obj` and
  compare its extents with the real object. `registration.support_aware: true`
  removes such plates, but may also cut away some faces at the bottom of the
  object.
- **Mesh generation can fail or vary.** TRELLIS.2 can stop with an empty sparse
  structure (`max(): Expected reduction dim ...`); another `mesh.seed` can help
  (seed 2 worked in one of the two cases seen; the other was not retried). It is
  not deterministic even with a fixed seed: repeated runs gave different meshes,
  one of which failed registration.
- **Many sequences fail**: missing detections or depth, rejected registrations,
  an infeasible force allocation, or a grasp that slips or knocks the object over.
  A completed simulation is not a successful grasp; check `summary.json` and the
  video.
- **Replan controls need a chosen grasp frame** and, for some objects, adjusted
  waypoint settings. With reconstructed inputs the force allocation is often
  infeasible; try other grasp frames, or `simulation.feedforward: false` for a
  PD-only run.
- The hand estimate comes from a single view; absolute depth is the least
  accurate quantity.
- Only the right hand and the 21 DexYCB objects (for masses and prompts) are
  supported.
- The outcome metrics classify a single rollout; they do not establish
  insensitivity to the time step or physical accuracy.

## Tests

With the `sim` environment, from the package root:

```bash
python -m unittest discover -s tests -t .
DEXYCB_ROOT=/path/to/data_root python -m unittest discover -s tests -t .   # also MANO tests
```

The MANO convention tests need `mano_models/MANO_RIGHT.pkl` and are skipped
without it. One registration test is an expected failure (the rotation
limitation above). The tests need no GPU and no model weights.
