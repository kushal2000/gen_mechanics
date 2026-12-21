"""Numbers for the 17 Dec quick test (T1): per arm, goals / episode (tensorboard episode_final/successes, every env of
every SAPG block, rank 0), the critics' losses, explained variance, epoch time and peak GPU memory; with v16's own
gen-0 / gen-10 logs over the same epochs as the reference.

    .venv_isaacsim/bin/python experiments/17dec_simtoolreal_dr/summarize_quick.py [--epochs 300] [--out <json>]
"""
import argparse
import csv
import glob
import json
import math
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPO = Path(__file__).resolve().parents[2]
FRAMES_PER_EPOCH = 49152 * 16  # same for 2x24,576 and 4x12,288
TL = REPO / "debug_outputs/train_logs/coevolve"
ARMS = {
    "scratch": [("v16 gen 0 (ref)", TL / "v16/evo_shell_motor/gen_0000", None)]
    + [(a, TL / f"17dec_t1_quick/{a}/gen_0000", REPO / f"debug_outputs/17dec_simtoolreal_dr/17dec_t1_quick/{a}/gen_0000")
       for a in ("A_v16", "B_critic", "B4_critic", "D_both")],
    "warm": [("v16 gen 10 (ref)", TL / "v16/evo_shell_motor/gen_0010", None)]
    + [(a, TL / f"17dec_t1_warm/{a}/gen_0000", REPO / f"debug_outputs/17dec_simtoolreal_dr/17dec_t1_warm/{a}/gen_0000")
       for a in ("wA_v16", "wB_critic", "wC_dr", "wD_both")],
}
TAGS = {"goals": "episode_final/successes", "c_loss": "losses/c_loss", "cval_loss": "losses/cval_loss",
        "ev": "info/explained_variance", "step_time": "performance/step_time", "update_time": "performance/rl_update_time",
        "keypoint_rew": "episode/reward/keypoint", "gate": "episode/allfingers/gate_share",
        "ep_len": "episode_lengths/step"}


def series(log_dir: Path):
    files = sorted(glob.glob(str(log_dir / "*/rank_0/*/summaries/events.*")))
    if not files:
        return None
    out = {}
    for f in files:
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        have = set(ea.Tags()["scalars"])
        for k, t in TAGS.items():
            if t in have:
                # the central-value trainer logs against its own per-rank frame counter: index by epoch instead
                pts = ([(i + 1, s.value) for i, s in enumerate(ea.Scalars(t))] if k == "cval_loss"
                       else [(s.step / FRAMES_PER_EPOCH, s.value) for s in ea.Scalars(t)])
                out.setdefault(k, []).extend(pts)
    return out


def window(s, lo, hi):
    v = [y for x, y in (s or []) if lo <= x < hi and not math.isnan(y)]
    return sum(v) / len(v) if v else float("nan")


def gpu_peak(gd):
    if gd is None or not (gd / "gpu_mem.csv").exists():
        return None
    peak = {}
    with open(gd / "gpu_mem.csv") as fh:
        for row in csv.reader(fh):
            if len(row) < 3 or "MiB" not in row[2] or not row[2].split()[0].isdigit():
                continue
            peak[row[1].strip()] = max(peak.get(row[1].strip(), 0), int(row[2].split()[0]))
    return peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--out", default=str(REPO / "debug_outputs/17dec_simtoolreal_dr/quick_summary.json"))
    a = ap.parse_args()
    E = a.epochs
    res = {}
    for group, arms in ARMS.items():
        print(f"\n== {group} (epochs 0-{E}) ==")
        print(f"{'arm':18s} {'last ep':>7s} {'goals 0-50':>10s} {'goals last50':>12s} {'kp rew last50':>13s} "
              f"{'c_loss':>8s} {'cval_loss':>9s} {'EV last50':>9s} {'s/epoch':>8s} {'update s':>8s} {'peak GPU MiB':>14s}")
        for name, log, gd in arms:
            s = series(log)
            if s is None:
                print(f"{name:18s} (no log yet)")
                continue
            last = max(x for x, _ in s["goals"]) if s.get("goals") else 0
            hi = min(E, last + 1)
            row = {"last_epoch": last, "goals_first50": window(s.get("goals"), 0, 50),
                   "goals_last50": window(s.get("goals"), hi - 50, hi),
                   "keypoint_rew_last50": window(s.get("keypoint_rew"), hi - 50, hi),
                   "c_loss_last50": window(s.get("c_loss"), hi - 50, hi),
                   "cval_loss_last50": window(s.get("cval_loss"), hi - 50, hi),
                   "ev_last50": window(s.get("ev"), hi - 50, hi),
                   "step_time": window(s.get("step_time"), 20, hi), "update_time": window(s.get("update_time"), 20, hi),
                   "gpu_peak_mib": gpu_peak(gd)}
            row["epoch_time"] = row["step_time"] + row["update_time"]
            res[f"{group}/{name}"] = row
            pk = max(row["gpu_peak_mib"].values()) if row["gpu_peak_mib"] else float("nan")
            print(f"{name:18s} {last:7.0f} {row['goals_first50']:10.3f} {row['goals_last50']:12.3f} "
                  f"{row['keypoint_rew_last50']:13.4f} {row['c_loss_last50']:8.4f} {row['cval_loss_last50']:9.4f} "
                  f"{row['ev_last50']:9.3f} {row['epoch_time']:8.2f} {row['update_time']:8.2f} {pk:14.0f}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
