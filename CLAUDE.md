# CLAUDE.md

## What this is
GaussTwin (ICRA 2026, Cai et al., TU Darmstadt): a real-time digital twin that couples
position-based dynamics (NVIDIA Warp; rigid bodies and a Cosserat-rod rope) with 3D Gaussian
splatting (gsplat). Each frame: predict with the simulator driven by the Franka joint states,
render the object's Gaussians into 3 RealSense views, optimise a pose/displacement against the
masked RGB images (EfficientTAM segmentation masks), and turn the result into "visual forces"
that correct the simulation.

## Layout
- `src/gausstwin/` package: `sim/` (PBD solver, model builder), `gaussians/` (visual forces),
  `tracker/{rope,rigid_body}/` (simulators used by the tracking scripts), `segmentation/`
  (EfficientTAM / SAM2 camera trackers), `scene_builders/` (building object/robot Gaussians;
  needs fused-ssim, torch-cluster), `save/` (pre-built object Gaussians and prompts for the two
  demo trajectories `rope_0000`, `teebig_0000`).
- `scripts/tracking/process_video.py` segments the videos into point clouds (visualisation only);
  `scripts/tracking/{rope,rigid}/track_*.py` run the tracker and write `result.usda`.
- `config/tracking/*.yaml` hold absolute paths (`data_dir`, checkpoints) that must be edited.
- `submodules/vision` (my_vision repo): sam2 and efficient_track_anything sources.
- Env vars `ROOT_DIR`, `GS_TWIN_DIR`, `FRANKA_DIR` are required (`env.sh`).

## Build / run (upstream)
`pixi install && pixi run build_repo` (also installs Isaac Sim/Lab, only needed to view
`result.usda` and to build the robot Gaussians), `pixi run download_ckpts`,
`pixi run download_demo` (7.1 GB), edit configs, `pixi run process_video_rope`, `pixi run track_rope`.

## Docker (replication)
- `Dockerfile`: CUDA 12.4.1 devel + Ubuntu 22.04 (Python 3.10), pip instead of pixi with the
  pixi.lock versions (torch 2.6.0+cu124, warp-lang 1.9.0, numpy 1.26.4); gsplat v1.5.3,
  fused-ssim, lycon, torch-cluster, sam2 and EfficientTAM built for sm_86/sm_89; segmentation
  weights baked in. No Isaac Sim.
- `docker/run_demo.sh` -> `docker/demo_track.py`: runs the upstream scripts unchanged via runpy
  with a rewritten config copy, no-op polyscope window, and wrappers that measure the per-frame
  mask IoU (object Gaussians rendered vs the tracker's segmentation mask, 3 views) and latency.
  Prints `[demo] RESULT: PASS|FAIL` (rope mean IoU >= 0.75, paper Fig. 4).
- Run: `docker run --rm --gpus all -v <data>/demo:/data:ro -v <out>:/out osrr/6cyc6__gausstwin:demo`
