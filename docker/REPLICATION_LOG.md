---
venue: ICRA
year: 2026
repo: 6cyc6__gausstwin
url: https://github.com/6cyc6/gausstwin
commit: 353949a
paper: "GaussTwin: Unified Simulation and Correction with Gaussian Splatting for Robotic Digital Twins"
languages: Python (PyTorch, NVIDIA Warp), CUDA (gsplat)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/run_demo.sh, docker/demo_track.py, docker/eval_rigid_pose.py
base_image: nvidia/cuda:12.4.1-devel-ubuntu22.04
gpu_required: "yes"
data: "downloaded: authors' demo.tar.gz from Hugging Face 6cyc6/gausstwin_dataset (7.07 GB; trajectories rope_0000 and teebig_0000 with 4 RGB-D views, Franka joint states and OptiTrack poses for the T-block); SAM2.1-small and EfficientTAM-s weights (baked into the image)"
demo: "upstream process_video.py (EfficientTAM segmentation, point clouds) and track_rope.py / track_rigid.py (PBD + 3DGS visual correction, result.usda) run unchanged on the full demo sequences (rope 900 frames, T-block 1560 frames); our wrapper measures rendered-vs-mask IoU, latency and T-block pose error against OptiTrack"
run_command: "docker build -t osrr/6cyc6__gausstwin:demo . && docker run --rm --gpus all -v <data>/demo:/data:ro -v <out>:/out osrr/6cyc6__gausstwin:demo"
result: partial
result_detail: "Full released demo tracked on an RTX 3080 Laptop, 3 runs. T-block (1560 frames) vs OptiTrack: TE 0.65-0.66 +- 0.24 cm, RE 3.42-3.43 +- 1.1 deg (paper Table II single push: 0.43 +- 0.17 cm, 3.32 +- 1.46 deg). Rope (900 frames): rendered-vs-EfficientTAM-mask IoU 0.573 (0.589 before the divergence; paper Fig. 4 over 0.75, measured with SAM2 masks); the rope simulation diverges at frame 876 of 900 in every run, when the recorded robot state jumps after 6 frozen frames. Latency 57-65 ms/frame (paper 36-42 ms on an RTX 4090). [demo] RESULT: FAIL (rope IoU criterion)"
fixes: "pixi.lock environment used (pip alone cannot satisfy numpy<2 with pin 3.9); Isaac Sim/Lab step of build_repo skipped (visualisation only); lycon built with -include pthread.h; numpy 1.26.4 and opencv-python 4.10 re-pinned after efficient_track_anything pulled numpy 2.2.6 / opencv 5.1; pip install -e . with build isolation (hatchling not in env); submodule fetched over HTTPS; configs rewritten to container paths; polyscope debug window no-op'd; scripts run from the output folder (they write result.usda to the cwd)"
image_size: 18.8 GB
build_minutes: 30
work_minutes: 110
date: "2026-12-20"
---

## Summary

Partial. This is a new log from the `nn_training` queue. GaussTwin needs no training: the
object Gaussians and segmentation prompts for the two demo trajectories ship in
`src/gausstwin/save/`, and the segmentation models (SAM2.1-small, EfficientTAM-s) are pretrained.
The released quick demo (segmentation of the videos, then rope and T-block tracking with
position-based dynamics corrected by 3D Gaussian splatting) was run headless in Docker on the
authors' full demo sequences, three times.

- **T-block, single-object push (1560 frames).** The demo ships OptiTrack poses, so the paper's
  Table II metric could be computed. Our evaluator gives TE 0.65 cm and RE 3.4 deg against the
  paper's 0.43 cm and 3.32 deg. The rotation error is within the paper's spread; the translation
  error is about 50 % higher but still under the paper's 1 cm claim. Over the sequence the block
  travels 5.2 cm and turns 165 deg.
- **Rope (900 frames).** Measured IoU is 0.57. Before the divergence at the end it is 0.59. The
  paper reports over 0.75. The paper used SAM2 masks and no evaluation script is released, so the
  metric is ours: it compares against the EfficientTAM mask the tracker itself uses. In all runs
  the rope simulation explodes at frame 876, where the recorded robot state jumps.
- **Latency.** We measured 57-65 ms per frame on the laptop GPU. The paper reports 36-42 ms on a
  desktop RTX 4090.

## Repository

- `src/gausstwin/`: PBD simulator on NVIDIA Warp (`sim/`), rigid and rope trackers
  (`tracker/{rigid_body,rope}/`), visual forces from gsplat rendering (`gaussians/`), EfficientTAM
  and SAM2 camera trackers (`segmentation/`), and pre-built object Gaussians and prompts
  (`save/rope_0000`, `save/teebig_0000`).
- `scripts/tracking/process_video.py` segments the videos into object point clouds (visualisation
  only). `scripts/tracking/{rope,rigid}/track_*.py` run the tracking loop and write `result.usda`.
- `submodules/vision` (repo `my_vision`): sam2 and efficient_track_anything sources.
- Setup is pixi (`pixi.toml`, `pixi.lock`). Isaac Sim / Isaac Lab are needed only to view
  `result.usda` and to build robot Gaussians.
- No evaluation script is released: nothing in the repo computes IoU, translation error or
  rotation error (`grep -rn "iou\|chamfer\|optitrack" src scripts` finds no metric code).

## Steps

1. Submodule `submodules/vision` (an `git@` URL) fetched over HTTPS with `--depth 1`. Paper
   (arXiv 2603.05108) read. Targets: Table II (real-world TE/RE, latency) and Fig. 4 (rope IoU
   "over 0.75").
2. Data size check. `demo.tar.gz` is 7.07 GB; the full dataset is 56 GB and is not needed for the
   demo. The demo has `trajectory_rope_0000` and `trajectory_teebig_0000`. The T-block trajectory
   includes `pose/teebig/<frame>.npy`: OptiTrack 4x4 poses, about 33 samples per frame.
3. First Dockerfile used plain pip with the `pixi.lock` versions. Two failures:
   - `opencv-python-headless<4.11` backtracked to a 4.5.3 sdist that builds numpy 1.19 (fails on
     Python 3.10).
   - The PyPI `pin==3.9.0` (pinocchio) depends on `cmeel-boost` with
     `numpy>=2.2`: `ResolutionImpossible` with `numpy==1.26.4`.
4. Switched to the authors' environment: pixi 0.63.2, `pixi install --frozen`,
   `CONDA_OVERRIDE_CUDA=12.4` (conda-forge pinocchio 3.9.0, numpy 1.26.4, torch 2.6.0+cu124,
   warp 1.9.0). Then the `build_repo` steps except Isaac Lab. Fixes:
   - lycon 0.2.0: `parallel.cc:427: 'pthread_self' was not declared` with the conda gcc 13 /
     sysroot 2.17. Fixed with `CXXFLAGS="$CXXFLAGS -include pthread.h"`.
   - Installing `efficient_track_anything` pulled `numpy-2.2.6` and `opencv-python-5.1.0`. Then
     lycon failed at import (`A module that was compiled using NumPy 1.x cannot be run in NumPy
     2.2.6`). Fixed by re-pinning `numpy==1.26.4` and `opencv-python==4.10.0.84` after the editable
     installs. Upstream's `pixi run build_repo` has the same order, so it probably hits this too
     (not checked outside Docker).
   - `pip install --no-build-isolation -e .` fails with `Cannot import 'hatchling.build'`, so the
     package uses normal isolation as upstream does. This installs torchaudio 2.11 from PyPI, which
     is unused by the code.
   - gsplat v1.5.3 and fused-ssim (commit a7c48d6) built for sm_86 and sm_89.
5. Driver `docker/demo_track.py`. It runs the upstream scripts unchanged via `runpy`, with:
   - a rewritten copy of `config/tracking/track_*.yaml` (data and checkpoint paths) under
     `ROOT_DIR=<out>/<task>`;
   - the read-only data symlinked into a writable folder;
   - polyscope's debug window made a no-op;
   - the scripts run from the output folder. The first run failed with `Unable to open
     /opt/gausstwin/scripts/tracking/rope/result.usda for write`.

   Its wrappers on `visual_correction`/`step_simulation` compute after every correction step:
   - the IoU between the object's rendered Gaussians and the tracker's segmentation mask, in the 3
     tracking views. Object Gaussians are coloured 1 and robot Gaussians 0, so the robot occludes
     the object; threshold 0.5.
   - the object state.

   Per-frame latency comes from the loop's own `Iter` value, minus the wrapper's time.
   The first IoU test gave 0.002: the tracker mask is 1 for background and 0 for the object
   (`tracker_TAM.py:144`). The polarity was fixed and checked on overlay images
   (`overlay_*.png`: red rendered, green mask, yellow both).
6. `docker/eval_rigid_pose.py` computes TE/RE against OptiTrack, using the last sample of
   `pose/teebig/<idx>.npy`, with `idx = disp + frame` as in `track_rigid.py`. The constant offset
   between the OptiTrack body frame and the simulated body frame (marker placement, simulator
   ground shift) is estimated once from the first tracked frame:
   `T_off = inv(T_gt[0]) @ T_sim[0]`. The authors' alignment is unknown.
7. Pass criterion, written before the full runs: rope mean IoU >= 0.75 (paper Fig. 4) and T-block
   mean TE < 1 cm (paper Sec. V-B, "positional error within 1 cm").
8. Full runs, `--gpus all --memory=20g`:
   - run 1 with `result.usda`;
   - run 2 with `DEMO_RENDER=0`;
   - run 3 with rope only, adding a render-threshold sweep.

   The GPU stayed below 72 °C.

## Result

Excerpts from `run1/demo.log` (render on) and `run2/demo.log` (render off):

```
[demo] process_video rope: 122.7 s
[demo] SUMMARY {"task": "rope", "exp": "rope_0000", "frames": 900, "render_usd": true, "iou_mean": 0.5728694544751306, ... "iou_per_view": [0.5927, 0.5829, 0.5430], "iou_min_frame": 0.0, "latency_ms_mean": 57.19 ...}
[demo] SUMMARY {"task": "rigid", "exp": "teebig_0000", "frames": 1560, "render_usd": true, "iou_mean": 0.87781578087451, ... "latency_ms_mean": 64.95 ...}
[demo] POSE {"frames": 1560, "TE_cm_mean": 0.6598, "TE_cm_std": 0.2423, "RE_deg_mean": 3.4211, "RE_deg_std": 1.1095, "TE_cm_max": 1.7707, "RE_deg_max": 7.4957, "gt_net_travel_cm": 5.1773, "gt_net_rotation_deg": 164.7071}
[demo] rope: frames=900 IoU=0.573 (views 0.593, 0.583, 0.543) latency=57.2 ms (median 56.9) on NVIDIA GeForce RTX 3080 Laptop GPU
[demo] rigid: frames=1560 IoU=0.878 (views 0.904, 0.869, 0.861) latency=64.9 ms (median 64.6) on NVIDIA GeForce RTX 3080 Laptop GPU
[demo] rigid vs OptiTrack: TE=0.66+-0.24 cm, RE=3.42+-1.11 deg (paper Table II single push, full: 0.43+-0.17 cm, 3.32+-1.46 deg)
[demo] RESULT: FAIL (criteria: rope mean IoU >= 0.75, paper Fig. 4; rigid mean TE < 1 cm, paper Sec. V-B)
```

| Metric | Paper | Run 1 (USD on) | Run 2 (USD off) | Run 3 (rope) |
|---|---|---|---|---|
| T-block TE, cm (Table II, single push, full) | 0.43 +- 0.17 | 0.66 +- 0.24 | 0.65 +- 0.24 | - |
| T-block RE, deg (Table II) | 3.32 +- 1.46 | 3.42 +- 1.11 | 3.43 +- 1.14 | - |
| T-block mask IoU, 3 views (ours, no paper value) | - | 0.878 | 0.877 | - |
| Rope IoU, all 900 frames (Fig. 4) | > 0.75 (SAM2 masks) | 0.573 | 0.573 | 0.573 |
| Rope IoU, frames 0-875 (before divergence) | - | 0.589 | 0.589 | 0.589 |
| Rope IoU at render threshold 0.1 / 0.3 / 0.7 | - | - | - | 0.582 / 0.576 / 0.566 |
| Latency, ms/frame, rope / T-block | 36-42 (RTX 4090, Sec. IV and Table II) | 57.2 / 64.9 | 60.0 / 61.5 | 58.5 / - |

Observations:

- **The rope tracker diverges at frame 876 of 900, in every run.** At that frame the rope
  particle positions jump from about 0.5 m to hundreds of metres (`run1/rope/obj_state.npy`), and
  the IoU is 0 from then on. The recorded robot state is frozen for frames idx 1050-1055 (the same
  `joint_pos_seq` in all files). At idx 1056 several joints jump by about 0.02 rad with the pusher
  next to the rope. The RGB frame at idx 1065 shows the rope still lying on the table. Is the
  penetration caused by this jump what blows up the simulation? Not confirmed.
- **The rope IoU stays at 0.55-0.62 for most of the sequence** (10th / 50th / 90th percentile
  0.548 / 0.591 / 0.625). The overlays show the rendered rope offset by a few pixels below the
  mask in all three views from the first frame, which costs a lot of IoU on a thin object. The
  IoU barely depends on the render threshold.
- **T-block error grows along the sequence.** TE is 0.10 cm over the first 100 frames and 0.75 cm
  over the last 100.

Outputs: `result.usda` for both tasks, per-frame IoU, latency, object states and overlays. They
are in the scratch output folder, which is deleted after this run.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/6cyc6__gausstwin.git
cd 6cyc6__gausstwin
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive --depth 1
docker build -t osrr/6cyc6__gausstwin:demo .
# demo data, 7.1 GB download (about 11 GB extracted)
mkdir -p <data> && cd <data> && bash <repo>/dataset/download_demo.sh   # creates <data>/demo
docker run --rm --gpus all --memory=20g -v <data>/demo:/data:ro -v <out>:/out osrr/6cyc6__gausstwin:demo
# options: -e DEMO_TASKS=rope|rigid, -e DEMO_FRAMES=30 (quick check), -e DEMO_RENDER=0 (no result.usda)
```

A full run of both tasks takes about 10 minutes on an RTX 3080 Laptop. That is about 4.5 min of
segmentation (including the first torch.compile of EfficientTAM) and 3.5 min of tracking. The demo
exits 1 when the criterion fails.

## Limitations / notes

- **Our metrics, not the authors'.** No evaluation code is released.
  - The rope IoU uses the tracker's EfficientTAM masks, not the SAM2 masks of the paper, and our
    rendering threshold.
  - The T-block TE/RE use a first-frame alignment between the OptiTrack and simulator body frames.
    Initial pose error is therefore hidden, and the numbers are not strictly comparable with
    Table II.
- **Only the two demo trajectories were tracked.** The demo has one rope and one single-push
  T-block trajectory. The full real-world dataset (56 GB: single, pushover, multi, rope) was not
  downloaded. The simulated benchmark (Table I), the baselines (SM, RBD), the ablations and the
  push planning (Table III) were not run; no code for them is in the repository.
- **Latency is on a laptop GPU.** It was measured on an RTX 3080 Laptop (16 GB). The paper used an
  RTX 4090 / RTX 6000 Ada, so the 57-65 ms cannot be compared directly. The authors'
  resolution (848x480) and settings were used unchanged; no out-of-memory error occurred, so no
  resolution or batch reduction was needed.
- **No CPU-only path.** gsplat and EfficientTAM need CUDA, and the tracker hard-codes `cuda:0` in
  `tracker_TAM.py`.
- **Isaac Sim was not used.** It is only needed to view `result.usda` or to build the robot
  Gaussians, which ship pre-built.
- **Two upstream build issues.** In upstream's own `build_repo` order, `efficient_track_anything`
  upgrades numpy to 2.x, which breaks lycon and violates the repo's `numpy<2`. The `isaaclab` pip
  step may also change versions. Neither was checked outside Docker.
- **Image size.** The image is large (18.8 GB): the CUDA devel base plus the pixi env with torch
  and CUDA wheels.
