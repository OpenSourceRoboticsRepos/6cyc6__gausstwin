#!/bin/bash
# GaussTwin headless demo: segmentation + point clouds (process_video.py), then tracking with
# visual correction (track_<task>.py) on the authors' demo trajectories, with mask IoU and latency.
# Env: DATA_DIR (default /data, demo folder with trajectory_*), OUT_DIR, DEMO_TASKS ("rope rigid"),
#      DEMO_FRAMES (0 = full sequence), DEMO_RENDER (1 = write result.usda), IOU_PASS (0.75).
set -eo pipefail
OUT_DIR=${OUT_DIR:-$(mktemp -d)}
DATA_DIR=${DATA_DIR:-/data}
DEMO_TASKS=${DEMO_TASKS:-"rope rigid"}
DEMO_FRAMES=${DEMO_FRAMES:-0}
IOU_PASS=${IOU_PASS:-0.75}
EXTRA=()
[ "${DEMO_RENDER:-1}" = "1" ] || EXTRA+=(--no-render)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for t in $DEMO_TASKS; do
  echo "[demo] ===== task: $t ====="
  python "$(dirname "$0")/demo_track.py" --task "$t" --out "$OUT_DIR/$t" --frames "$DEMO_FRAMES" "${EXTRA[@]}" \
    2>&1 | tr '\r' '\n' | grep -v "Tracking Progress\|^ *[0-9]*%|" | tee "$OUT_DIR/$t.log"
  ls -la "$OUT_DIR/$t"/result.usda 2>/dev/null || true
  if [ "$t" = "rigid" ]; then
    cfg="$OUT_DIR/$t/config/tracking/track_rigid.yaml"
    val() { grep "^$1:" "$cfg" | head -1 | cut -d: -f2 | cut -d'#' -f1 | tr -d ' "'; }
    python "$(dirname "$0")/eval_rigid_pose.py" "$OUT_DIR/$t" "$DATA_DIR/trajectory_$(val exp_name)" \
      "$(val gt_id)" "$(val disp)" "$(val max_idx)" | tee -a "$OUT_DIR/$t.log"
  fi
done
python - "$OUT_DIR" "$IOU_PASS" $DEMO_TASKS <<'PY'
import json, sys
out, thr, tasks = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
ok = True
for t in tasks:
    s = json.load(open(f"{out}/{t}/summary.json"))
    print(f"[demo] {t}: frames={s['frames']} IoU={s['iou_mean']:.3f} (views {', '.join(f'{v:.3f}' for v in s['iou_per_view'])}) "
          f"latency={s['latency_ms_mean']:.1f} ms (median {s['latency_ms_median']:.1f}) on {s['gpu']}")
    if t == "rigid":
        p = json.load(open(f"{out}/{t}/pose_error.json"))
        print(f"[demo] rigid vs OptiTrack: TE={p['TE_cm_mean']:.2f}+-{p['TE_cm_std']:.2f} cm, RE={p['RE_deg_mean']:.2f}+-{p['RE_deg_std']:.2f} deg "
              f"(paper Table II single push, full: 0.43+-0.17 cm, 3.32+-1.46 deg)")
        ok = ok and p["TE_cm_mean"] < 1.0
    if t == "rope":
        ok = ok and s["iou_mean"] >= thr
print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'} (criteria: rope mean IoU >= {thr}, paper Fig. 4; rigid mean TE < 1 cm, paper Sec. V-B)")
sys.exit(0 if ok else 1)
PY
