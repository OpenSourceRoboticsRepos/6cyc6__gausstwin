"""Headless driver for the GaussTwin quick demo (rope / rigid tracking).

Runs the upstream scripts unchanged (scripts/tracking/process_video.py and
scripts/tracking/<task>/track_<task>.py) through runpy, after:
  * writing a copy of config/tracking/track_<task>.yaml with this container's paths,
  * turning the polyscope debug window in process_video.py into a no-op,
  * wrapping the simulator's visual_correction / step_simulation to measure, after every
    correction step, the IoU between the object's rendered 3D Gaussians (robot Gaussians
    occlude it) and the segmentation mask that the tracker itself uses (3 tracking views),
  * recording the per-frame latency printed by the tracking loop.

Usage: python demo_track.py --task rope|rigid --out <dir> [--frames N] [--no-render] [--skip-process]
"""
import argparse
import json
import os
import runpy
import sys
import time

import numpy as np

REPO = os.environ.get("REPO_DIR", "/opt/gausstwin")
CKPT = os.environ.get("CKPT_DIR", "/opt/ckpt")
DATA = os.environ.get("DATA_DIR", "/data")


def write_config(task, work, frames, render):
    src = os.path.join(REPO, "config/tracking", f"track_{task}.yaml")
    dst_dir = os.path.join(work, "config/tracking")
    os.makedirs(dst_dir, exist_ok=True)
    out = []
    with open(src) as f:
        for line in f:
            key = line.split(":", 1)[0].strip()
            if key == "data_dir":
                line = f'data_dir: "{os.path.join(work, "data")}"\n'
            elif key == "sam2_checkpoint":
                line = f'sam2_checkpoint: "{CKPT}/sam2.1_hiera_small.pt"\n'
            elif key == "tam_checkpoint":
                line = f'tam_checkpoint: "{CKPT}/efficienttam_s_512x512.pt"\n'
            elif key == "render":
                line = f"render: {render}\n"
            elif key == "length" and frames:
                line = f"length: {frames}\n"
            out.append(line)
    with open(os.path.join(dst_dir, f"track_{task}.yaml"), "w") as f:
        f.writelines(out)
    exp = [ln.split(":", 1)[1].strip().strip('"') for ln in out if ln.startswith("exp_name")][0]
    return exp


def link_data(work, exp):
    """Symlink the (read-only) trajectory into a writable folder; the scripts write outputs there."""
    src = os.path.join(DATA, f"trajectory_{exp}")
    dst = os.path.join(work, "data", f"trajectory_{exp}")
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        if name in ("pcl_output", "mask", "vis"):
            continue
        link = os.path.join(dst, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join(src, name), link)


def run_script(path, argv, workdir):
    """Run an upstream script as __main__ from workdir (it writes result.usda to the cwd)."""
    cwd = os.getcwd()
    os.chdir(workdir)
    sys.argv = [path] + argv
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    finally:
        os.chdir(cwd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["rope", "rigid"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--skip-process", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    work = os.path.abspath(args.out)
    os.makedirs(work, exist_ok=True)
    exp = write_config(args.task, work, args.frames, not args.no_render)
    link_data(work, exp)
    os.environ["ROOT_DIR"] = work  # only used by gausstwin to locate config/

    import cv2
    import torch
    import tqdm
    import polyscope as ps
    from gsplat import rasterization

    for name in ("init", "show", "set_up_dir", "set_ground_plane_mode", "register_point_cloud"):
        setattr(ps, name, lambda *a, **k: None)

    if not args.skip_process:
        t0 = time.time()
        run_script(os.path.join(REPO, "scripts/tracking/process_video.py"), ["--obj", args.task], work)
        print(f"[demo] process_video {args.task}: {time.time() - t0:.1f} s", flush=True)

    if args.task == "rope":
        from gausstwin.tracker.rope.rope_sim import RopeSimulator as Sim
        obj_attr = "rope_indices"
    else:
        from gausstwin.tracker.rigid_body.rigid_sim import RigidMultiSimulator as Sim
        obj_attr = "rigid_indices"

    rec = {"iou_thr": [], "iou": [], "hook_s": [], "iter_s": [], "obj_state": []}
    state = {"masks": None}
    orig_vc, orig_ss = Sim.visual_correction, Sim.step_simulation

    def visual_correction(self, gt_pixels, gt_masks, *a, **k):
        state["masks"] = gt_masks
        return orig_vc(self, gt_pixels, gt_masks, *a, **k)

    def step_simulation(self, *a, **k):
        res = orig_ss(self, *a, **k)
        if k.get("render") and state["masks"] is not None:
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                self.transform_gaussians()
                gs = self.gaussian_state
                obj_idx = getattr(self.gaussian_model, obj_attr)
                colors = torch.zeros_like(gs.colors[..., :3]) if gs.colors.dim() == 2 else torch.zeros(
                    (gs.means.shape[0], 3), device=gs.means.device)
                colors[obj_idx] = 1.0
                img, _, _ = rasterization(
                    means=gs.means, quats=gs.quats, scales=gs.scales, colors=colors,
                    opacities=gs.opacities, viewmats=self.cam.viewmats, Ks=self.cam.Ks,
                    width=self.cam.W, height=self.cam.H, packed=False, camera_model="pinhole",
                    render_mode="RGB",
                )
                pred = img[..., 0] > 0.5  # (N, H, W)
                ious = []
                for v, m in enumerate(state["masks"]):
                    gt = m < 0.5  # tracker masks: 1 = background, 0 = object
                    union = (pred[v] | gt).sum().item()
                    ious.append((pred[v] & gt).sum().item() / union if union else float("nan"))
                rec["iou"].append(ious)
                sweep = []  # sensitivity of the IoU to the render threshold
                for thr in (0.1, 0.3, 0.7):
                    pr = img[..., 0] > thr
                    gts = torch.stack([m < 0.5 for m in state["masks"]])
                    sweep.append(((pr & gts).sum().item() / max((pr | gts).sum().item(), 1)))
                rec["iou_thr"].append(sweep)
                if len(rec["iou"]) % 100 == 1:  # overlay: red = rendered object, green = mask
                    ov = np.zeros((pred.shape[1], pred.shape[2] * pred.shape[0], 3), np.uint8)
                    for v, m in enumerate(state["masks"]):
                        sl = slice(v * pred.shape[2], (v + 1) * pred.shape[2])
                        ov[:, sl, 2] = pred[v].cpu().numpy() * 255
                        ov[:, sl, 1] = (m < 0.5).cpu().numpy() * 255
                    cv2.imwrite(os.path.join(work, f"overlay_{len(rec['iou']) - 1:04d}.png"), ov)
                if args.task == "rope":
                    rec["obj_state"].append(self.state_0.particle_q.numpy()[:, :3].tolist())
                else:
                    rec["obj_state"].append(self.state_0.body_q.numpy()[-1].tolist())
            torch.cuda.synchronize()
            rec["hook_s"].append(time.time() - t0)
            state["masks"] = None
        return res

    Sim.visual_correction, Sim.step_simulation = visual_correction, step_simulation

    orig_postfix = tqdm.tqdm.set_postfix

    def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
        d = ordered_dict or kwargs
        if isinstance(d, dict) and "Iter" in d:
            rec["iter_s"].append(float(str(d["Iter"]).rstrip("s")))
        return orig_postfix(self, ordered_dict, refresh, **kwargs)

    tqdm.tqdm.set_postfix = set_postfix

    t0 = time.time()
    run_script(os.path.join(REPO, f"scripts/tracking/{args.task}/track_{args.task}.py"),
               ["--seed", str(args.seed)], work)
    wall = time.time() - t0

    iou = np.array(rec["iou"], dtype=float)
    iter_s = np.array(rec["iter_s"])
    hook = np.array(rec["hook_s"][: len(iter_s)])
    lat_ms = (iter_s - hook) * 1000.0
    summary = {
        "task": args.task, "exp": exp, "frames": int(len(iou)), "render_usd": not args.no_render,
        "iou_mean": float(np.nanmean(iou)), "iou_std": float(np.nanstd(iou.mean(axis=1))),
        "iou_per_view": np.nanmean(iou, axis=0).tolist(),
        "iou_min_frame": float(np.nanmin(iou.mean(axis=1))),
        "iou_thr_0.1_0.3_0.7": np.mean(rec["iou_thr"], axis=0).tolist(),
        "latency_ms_mean": float(lat_ms.mean()), "latency_ms_median": float(np.median(lat_ms)),
        "latency_ms_mean_after_10": float(lat_ms[10:].mean()) if len(lat_ms) > 10 else float("nan"),
        "track_wall_s": wall, "gpu": torch.cuda.get_device_name(0),
    }
    with open(os.path.join(work, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    np.save(os.path.join(work, "iou_per_frame.npy"), iou)
    np.save(os.path.join(work, "obj_state.npy"), np.array(rec["obj_state"], dtype=np.float32))
    np.save(os.path.join(work, "latency_ms.npy"), lat_ms)
    print("[demo] SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
