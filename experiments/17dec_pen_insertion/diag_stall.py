"""Where does the zero-shot v16 policy's pen stop in pen_insert's insert phase (17 Dec 2026)? For each env, at its closest
approach to goal B (first episode): the pen's lower end above the table, its centre relative to the socket (x, y, z),
its tilt from vertical, its roll misalignment to the hole's sides (folded to 0-45 deg), whether its lower end is above
the rim, and the keypoint distance itself.
    .venv_isaacsim/bin/python experiments/17dec_pen_insertion/diag_stall.py [--envs-per-hand 64] [--designs a,b,c]
Writes debug_outputs/17dec_pen_insertion/zero_shot/diag_stall.json."""
from __future__ import annotations

import argparse, json, math, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
DEFAULT = "g0049r05_187538,g0049r05_116642,g0049r05_196898,g0049r05_050336"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs-per-hand", type=int, default=64); ap.add_argument("--designs", default=DEFAULT)
    ap.add_argument("--gen", type=int, default=49); ap.add_argument("--max-steps", type=int, default=1300)
    a = ap.parse_args()
    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([]); la.headless = True
    app = AppLauncher(la).app  # noqa: F841
    try:
        run(a)
    except Exception:
        import traceback; traceback.print_exc()
    os._exit(0)


def run(a) -> None:
    import numpy as np, torch
    from isaaclab.utils.math import quat_apply
    import common as C
    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    man = json.loads(C.DESIGNS.read_text())
    want = a.designs.split(",")
    sub = C.OUT / "zero_shot/diag_manifest.json"
    sub.write_text(json.dumps({**man, "hands": [h for h in man["hands"] if h["id"] in want]}))
    ref = f"multi:template:{sub}"
    n = a.envs_per_hand * len(want)
    cfg, full = C.make_cfg(a.gen, ref, n, "pen_insert", seed=11)
    env = InHandOlympicsEnv(cfg)
    obs, _ = env.reset()
    player = C.make_player(full, ref, str(C.RUN / f"gen_{a.gen:04d}/policy.pth"), obs["policy"].shape[-1],
                           env.action_space.shape[-1], env.device, n)
    obs, _ = env.reset()
    task, dev, c = env.tasks[0], env.device, cfg.pen_insert
    top = cfg.table.top_height
    best = torch.full((n,), float("inf"), device=dev)
    rec = torch.zeros(n, 8, device=dev)        # lower end, rel x, rel y, rel z, tilt deg, roll mis deg, dist, steps-in-B
    live = torch.ones(n, dtype=torch.bool, device=dev)
    b_steps = torch.zeros(n, device=dev)
    was_b = torch.zeros(n, dtype=torch.bool, device=dev)
    ex_ = torch.tensor([[1.0, 0, 0]], device=dev).expand(n, 3)
    ey_ = torch.tensor([[0.0, 1, 0]], device=dev).expand(n, 3)
    for s in range(a.max_steps):
        with torch.no_grad():
            act = player.get_normalized_action(obs["policy"])
        obs, _, term, trunc, _ = env.step(act)
        inb = live & (task.phase == 1) & was_b      # env.goal_dist is still the distance to A on the switching step
        was_b = task.phase == 1
        b_steps += inb.float()
        d = env.goal_dist
        better = inb & (d < best)
        if bool(better.any()):
            pos, quat = env.pen_pose()
            ax = quat_apply(quat, ex_)
            tilt = torch.rad2deg(torch.acos(ax[:, 2].abs().clamp(max=1.0)))
            yw = quat_apply(quat, ey_)
            ang = torch.rad2deg(torch.atan2(yw[:, 1], yw[:, 0]) - task.socket_yaw) % 90.0
            mis = torch.minimum(ang, 90.0 - ang)
            rel = pos - task.socket_pos
            row = torch.stack([env.pen_lowest_height(), rel[:, 0], rel[:, 1], rel[:, 2], tilt, mis, d, b_steps], -1)
            rec = torch.where(better.unsqueeze(1), row, rec)
            best = torch.where(better, d, best)
        live &= ~(term | trunc)
        if not bool(live.any()):
            break
    m = torch.isfinite(best)
    R = rec[m].cpu().numpy()
    rim = c.plate + c.depth
    out = {"envs_reaching_B_phase": int(m.sum()), "of": n, "rim_above_table_mm": rim * 1000,
           "B_goal_lower_end_mm": (c.plate + c.floor_gap) * 1000}
    names = ["lower_end_above_table_mm", "rel_x_mm", "rel_y_mm", "rel_z_centre_mm", "tilt_deg", "roll_misalign_deg",
             "goal_dist_mm", "steps_in_B_phase_before_min"]
    scale = [1000, 1000, 1000, 1000, 1, 1, 1000, 1]
    for k, (nm, sc) in enumerate(zip(names, scale)):
        v = R[:, k] * sc
        out[nm] = {"p10": float(np.percentile(v, 10)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
    lower = R[:, 0]
    radial = np.hypot(R[:, 1], R[:, 2])
    out["share_lower_end_at_or_above_rim"] = float((lower >= rim - 0.003).mean())
    out["share_centre_within_5mm_of_hole_axis"] = float((radial < 0.005).mean())
    out["share_roll_misaligned_over_2deg"] = float((R[:, 5] > 2.0).mean())
    out["share_tilt_over_10deg"] = float((R[:, 4] > 10).mean())
    out["rows_sample"] = [[round(float(x), 4) for x in r] for r in R[:12]]
    p = C.OUT / "zero_shot/diag_stall.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
