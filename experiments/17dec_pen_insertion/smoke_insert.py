"""pen_insert smoke test (17 Dec 2026), on v16 gen 49's training env settings and the 30 selected designs:
  1. reset geometry: socket where the task put it, pen-to-socket gap, fingertips inside the socket's footprint at reset;
  2. drop test: the hand moved out of the way, the pen teleported onto goal A (upright over the hole) with a roll error
     and / or a lateral offset per env, then left to fall -- does an aligned pen drop into the 0.5 mm slot (goal B
     counted, episode ended "max_successes") and a misaligned one jam on the rim (no tunnelling, no explosion)?
  3. speed: env steps per second with zero actions at --fps-envs envs.
    .venv_isaacsim/bin/python experiments/17dec_pen_insertion/smoke_insert.py [--physx default|p2p] [--envs 240]
Writes debug_outputs/17dec_pen_insertion/smoke/<physx>.json."""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

# per-variant (roll error deg about the pen's axis, lateral offset mm along the hole's x, tilt deg about the hole's y
# through the pen's lower end)
VARIANTS = [(0, 0, 0), (0.5, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (5, 0, 0), (10, 0, 0), (45, 0, 0), (0, 0.3, 0),
            (0, 1, 0), (0, 3, 0), (1, 0.3, 0)]
VARIANTS_ROUND = [(0, 0, 0), (10, 0, 0), (45, 0, 0), (0, 0, 1), (0, 0, 3), (0, 0, 5), (0, 0.3, 0), (0, 0.5, 0), (0, 0.7, 0),
                  (0, 1, 0), (0, 3, 0)]

P2P_PHYSX = dict(bounce_threshold_velocity=0.02, friction_offset_threshold=0.01, friction_correlation_distance=0.0005,
                 gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4, gpu_total_aggregate_pairs_capacity=2 ** 23,
                 gpu_max_rigid_contact_count=2 ** 23, gpu_max_rigid_patch_count=2 ** 23, gpu_collision_stack_size=2 ** 31)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--physx", choices=("default", "p2p"), default="default")
    ap.add_argument("--envs", type=int, default=240); ap.add_argument("--fps-envs", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=49)
    ap.add_argument("--peg", choices=("none", "round"), default="none")
    ap.add_argument("--clearance", type=float, default=None, help="mm per side (default PenInsertCfg's)")
    ap.add_argument("--peg-contact-offset", type=float, default=None, help="mm (default PenInsertCfg's)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--socket-on-table", type=int, default=0, help="1: PenInsertCfg.socket_on_table (socket = table shapes)")
    ap.add_argument("--env-class", choices=("plain", "coevolve"), default="plain",
                    help="coevolve: thread 1's training env (coevolution.coevolve.shell_env, shells + all-fingers env; "
                         "ALLF_ON=0 here so the scripted drop can count)")
    a = ap.parse_args()
    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([]); la.headless = True
    app = AppLauncher(la).app  # noqa: F841
    try:
        res = run(a)
        out = Path(__file__).resolve().parents[2] / "debug_outputs/17dec_pen_insertion/smoke"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{a.physx}_{a.env_class}{a.tag}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1), flush=True)
    except Exception:
        import traceback; traceback.print_exc()
    os._exit(0)


def build(a, n):
    import common as C
    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    cfg, full = C.make_cfg(a.gen, f"multi:template:{C.DESIGNS}", n, "pen_insert")
    cfg.pen_insert.peg = a.peg
    cfg.pen_insert.socket_on_table = bool(a.socket_on_table)
    if a.clearance is not None:
        cfg.pen_insert.clearance = a.clearance / 1000
    if a.peg_contact_offset is not None:
        cfg.pen_insert.peg_contact_offset = a.peg_contact_offset / 1000
    if a.physx == "p2p":
        for k, v in P2P_PHYSX.items():
            setattr(cfg.sim.physx, k, v)
    if a.env_class == "coevolve":
        os.environ["ALLF_ON"] = "0"
        from coevolution.coevolve.shell_env import ShellOlympicsEnv
        env = ShellOlympicsEnv(cfg)
    else:
        env = InHandOlympicsEnv(cfg)
    return env, cfg, full


def run(a) -> dict:
    import torch
    from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul
    env, cfg, _ = build(a, a.envs)
    task = env.tasks[0]
    c = cfg.pen_insert
    obs, _ = env.reset()
    dev, n = env.device, env.num_envs
    res = {"physx": a.physx, "env_class": type(env).__name__, "envs": n, "goal_max_successes": cfg.goal.max_successes}
    # --- 1. reset geometry ---
    sock_w = env.socket.data.root_pos_w - env.scene.env_origins
    res["socket_pos_err_mm"] = float((sock_w - task.socket_pos).norm(dim=-1).max()) * 1000
    pen, _ = env.pen_pose()
    res["pen_socket_dist_min_cm"] = float((pen[:, :2] - task.socket_pos[:, :2]).norm(dim=-1).min()) * 100
    tips = env.fingertips()
    rel = tips - task.socket_pos.unsqueeze(1)
    half = cfg.pen.diameter / 2 + c.clearance + c.wall + 0.005
    inside = ((rel[..., 0].abs() < half) & (rel[..., 1].abs() < half) & (rel[..., 2] < task.rim + 0.005)
              & (env.tip_valid > 0))
    res["reset_envs_tip_in_socket_footprint"] = float(inside.any(1).float().mean())
    res["obs_dim"] = int(obs["policy"].shape[-1])
    res["onehot_slot"] = int(env.task_onehot()[0].argmax())
    # --- 2. drop test ---
    q = env.robot.data.joint_pos.clone()
    w = env.wrist_ids
    q[:, w[0]] = -0.10
    q[:, w[1]] = -torch.sign(task.socket_pos[:, 1]) * 0.10
    q[:, w[2]] = 0.20
    for _ in range(150):                                    # the hand up and away (0.1 m/s)
        env.step(env.action_toward(q))
        q[:, env.hand_ids] = env.robot.data.joint_pos[:, env.hand_ids]
    # fresh episodes may have started (timeouts): re-place everything from the task's state
    ids = torch.arange(n, device=dev)
    VV = VARIANTS_ROUND if task.round else VARIANTS
    v = ids % len(VV)
    roll = torch.tensor([math.radians(r) for r, _, _ in VV], device=dev)[v]
    off = torch.tensor([o / 1000 for _, o, _ in VV], device=dev)[v]
    tilt = torch.tensor([math.radians(t) for _, _, t in VV], device=dev)[v]
    task.phase[:] = 0
    task._goal(ids)
    env.successes[:] = 0; env.near_goal_steps[:] = 0; env.episode_length_buf[:] = 0
    gq = env.goal_quat.clone()
    axis = quat_apply(gq, torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(n, 3))
    pq = quat_mul(quat_from_angle_axis(roll, axis), gq)
    from isaacsimenvs.inhand_olympics.goals import yaw_quat
    hx = quat_apply(yaw_quat(task.socket_yaw), torch.tensor([[1.0, 0, 0]], device=dev).expand(n, 3))   # the hole's x
    hy = quat_apply(yaw_quat(task.socket_yaw), torch.tensor([[0.0, 1, 0]], device=dev).expand(n, 3))   # the hole's y
    low = env.goal_pos + axis * task.lower_to_centre                     # the pen's lower end (its +x end points down)
    qt = quat_from_angle_axis(tilt, hy)
    pos0 = low + quat_apply(qt, env.goal_pos - low)
    env.place_pen(ids, pos0 + hx * off.unsqueeze(1), quat_mul(qt, pq))
    done_goals = torch.full((n,), float("nan"), device=dev)
    reason = ["?"] * n
    low_min = torch.full((n,), 9.0, device=dev)
    zmax = torch.zeros(n, device=dev)
    for step in range(240):
        obs, _, term, trunc, ex = env.step(env.action_toward(q))
        q[:, env.hand_ids] = env.robot.data.joint_pos[:, env.hand_ids]
        live = done_goals.isnan()
        low_min = torch.where(live, torch.minimum(low_min, env.pen_lowest_height()), low_min)
        zmax = torch.where(live, torch.maximum(zmax, env.pen.data.root_lin_vel_w.norm(dim=-1)), zmax)
        d = (term | trunc) & live
        if bool(d.any()):
            fin = ex["episode_final"]
            done_goals = torch.where(d, fin["successes"].float(), done_goals)
            for i in d.nonzero().flatten().tolist():
                reason[i] = next((r for r in ("max_successes", "timeout", "dropped", "fell", "away", "off_course")
                                  if bool(fin[f"done_{r}"][i])), "?")
    still = done_goals.isnan()
    pos, quat = env.pen_pose()
    depth_in = (cfg.table.top_height + task.rim) - (env.pen_lowest_height() + cfg.table.top_height)
    rows = []
    for k, (r, o, t) in enumerate(VV):
        m = v == k
        g = torch.where(still, env.successes, done_goals)[m]
        rows.append({"roll_err_deg": r, "offset_mm": o, "tilt_deg": t, "envs": int(m.sum()),
                     "inserted_share": float((g >= 2).float().mean()),
                     "goal_A_share": float((g >= 1).float().mean()),
                     "ended_max_successes": float(sum(reason[i] == "max_successes" for i in m.nonzero().flatten().tolist()) / m.sum()),
                     "other_endings": sorted({reason[i] for i in m.nonzero().flatten().tolist()} - {"max_successes"}),
                     "pen_lowest_min_mm_above_table": float(low_min[m].min()) * 1000,
                     "pen_speed_max_ms": float(zmax[m].max()),
                     "still_running_depth_below_rim_mm": float(depth_in[m & still].mean()) * 1000 if bool((m & still).any()) else None})
    res["drop_test"] = rows
    res["floor_mm_above_table"] = c.plate * 1000
    res["peg"], res["clearance_mm"] = c.peg, c.clearance * 1000
    res["rim_mm_above_table"] = task.rim * 1000
    # --- 3. speed (zero actions on a fresh, bigger env would need a second process; here: this env's step rate) ---
    t0 = time.time()
    zero = torch.zeros(n, env.action_space.shape[-1], device=dev)
    for _ in range(100):
        env.step(zero)
    torch.cuda.synchronize()
    res["env_steps_per_s_small"] = round(100 * n / (time.time() - t0))
    return res


if __name__ == "__main__":
    main()
