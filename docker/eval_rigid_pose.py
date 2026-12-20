"""Translation / rotation error of the tracked rigid object against the OptiTrack poses
shipped with the demo trajectory (pose/<gt_id>/<frame>.npy, last sample of each frame).

The OptiTrack rigid-body frame and the simulated body frame differ by a fixed, unknown offset
(marker placement, ground-height shift of the simulator), so the offset is estimated once
from the first tracked frame, T_off = inv(T_gt[0]) @ T_sim[0], and every later GT pose is
mapped with it. This is our evaluator: the authors' evaluation script is not released.

Usage: python eval_rigid_pose.py <run_dir> <trajectory_dir> <gt_id> <disp> <max_idx>
"""
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def main():
    run_dir, traj, gt_id = sys.argv[1], sys.argv[2], sys.argv[3]
    disp, max_idx = int(sys.argv[4]), int(sys.argv[5])
    sim = np.load(os.path.join(run_dir, "obj_state.npy"))  # (T, 7) p xyz + q xyzw
    T_sim = np.tile(np.eye(4), (len(sim), 1, 1))
    T_sim[:, :3, :3] = Rotation.from_quat(sim[:, 3:7]).as_matrix()
    T_sim[:, :3, 3] = sim[:, :3]
    idx = [min(i, max_idx) + disp for i in range(len(sim))]
    T_gt = np.stack([np.load(os.path.join(traj, "pose", gt_id, f"{k}.npy"))[-1] for k in idx])
    T_off = np.linalg.inv(T_gt[0]) @ T_sim[0]
    T_ref = T_gt @ T_off
    te = np.linalg.norm(T_ref[:, :3, 3] - T_sim[:, :3, 3], axis=1) * 100.0  # cm
    dR = np.einsum("nji,njk->nik", T_ref[:, :3, :3], T_sim[:, :3, :3])
    re = np.degrees(Rotation.from_matrix(dR).magnitude())
    gt_travel = np.linalg.norm(T_gt[-1, :3, 3] - T_gt[0, :3, 3]) * 100.0
    gt_yaw = np.degrees(Rotation.from_matrix(T_gt[0, :3, :3].T @ T_gt[-1, :3, :3]).magnitude())
    res = {"frames": len(te), "TE_cm_mean": float(te.mean()), "TE_cm_std": float(te.std()),
           "RE_deg_mean": float(re.mean()), "RE_deg_std": float(re.std()),
           "TE_cm_max": float(te.max()), "RE_deg_max": float(re.max()),
           "gt_net_travel_cm": float(gt_travel), "gt_net_rotation_deg": float(gt_yaw)}
    with open(os.path.join(run_dir, "pose_error.json"), "w") as f:
        json.dump(res, f, indent=1)
    np.save(os.path.join(run_dir, "pose_error_per_frame.npy"), np.stack([te, re], axis=1))
    print("[demo] POSE " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
