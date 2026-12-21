"""Zero-shot eval of a v16 policy on pen_insert (or pen_repose, the reference) over the selected designs (17 Dec 2026):
one Isaac scene, multi:template of debug_outputs/17dec_pen_insertion/designs/manifest.json, --envs-per-hand envs per
design, each env's FIRST episode, sampled actions (as every eval; --deterministic for the mean). The all-fingers gate is
off (the plain env, as every transfer eval). The policy sees its training observations; --onehot repose shows it
pen_repose's task slot instead of pen_insert's (slot 6 was never seen in training).

    .venv_isaacsim/bin/python experiments/17dec_pen_insertion/zero_shot_insert.py --gen 49 --task pen_insert \
        [--onehot native|repose] [--envs-per-hand 64] [--physx default|p2p] --tag <name>
Writes debug_outputs/17dec_pen_insertion/zero_shot/<tag>.json (per design + overall) and <tag>.npz (per env)."""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
REASONS = ("max_successes", "timeout", "dropped", "fell", "away", "off_course")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=49); ap.add_argument("--task", default="pen_insert")
    ap.add_argument("--onehot", choices=("native", "repose"), default="native")
    ap.add_argument("--envs-per-hand", type=int, default=64); ap.add_argument("--seed", type=int, default=7400)
    ap.add_argument("--max-steps", type=int, default=6000); ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--physx", choices=("default", "p2p"), default="default")
    ap.add_argument("--policy", default="", help="a .pth (default: the run's gen_<gen>/policy.pth)")
    ap.add_argument("--clearance", type=float, default=None, help="mm per side (default: PenInsertCfg's, 0.5)")
    ap.add_argument("--pre-insert-tol", type=float, default=None,
                    help="mm: goal A's tolerance (default: none -> the env's first-goal tolerance, 30 mm in v16)")
    ap.add_argument("--out-dir", default="zero_shot", help="under debug_outputs/17dec_pen_insertion")
    ap.add_argument("--keypoints", default="axis", choices=("axis", "corners"),
                    help="pen.keypoints: axis (v16's, roll-blind) or corners (bounding-box corners, full 6D)")
    ap.add_argument("--peg", default="none", choices=("none", "round"), help="pen_insert.peg: the round peg (mjfit hole)")
    ap.add_argument("--obs-keypoints", default=None, choices=("axis", "corners"),
                    help="pen.obs_keypoints: the observations' keypoints only (default: --keypoints')")
    ap.add_argument("--tag", required=True)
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
    import common as C
    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from smoke_insert import P2P_PHYSX
    man = json.loads(C.DESIGNS.read_text())
    ref = f"multi:template:{C.DESIGNS}"
    n = a.envs_per_hand * len(man["hands"])
    cfg, full = C.make_cfg(a.gen, ref, n, a.task, seed=a.seed)
    if a.physx == "p2p":
        for k, v in P2P_PHYSX.items():
            setattr(cfg.sim.physx, k, v)
    cfg.pen.keypoints = a.keypoints
    cfg.pen_insert.peg = a.peg
    cfg.pen.obs_keypoints = a.obs_keypoints
    if a.clearance is not None:
        cfg.pen_insert.clearance = a.clearance / 1000
    if a.pre_insert_tol is not None:
        cfg.pen_insert.pre_insert_tolerance = a.pre_insert_tol / 1000
    t0 = time.time()
    env = InHandOlympicsEnv(cfg)
    if a.onehot == "repose":
        C.alias_onehot(env, "pen_repose")
    obs, _ = env.reset()
    policy = a.policy or str(C.RUN / f"gen_{a.gen:04d}/policy.pth")
    player = C.make_player(full, ref, policy, obs["policy"].shape[-1], env.action_space.shape[-1], env.device, n)
    obs, _ = env.reset()
    print(f"[zs-insert] {len(man['hands'])} designs x {a.envs_per_hand} envs, task {a.task}, one-hot slot "
          f"{int(env.task_onehot()[0].argmax())}, built in {time.time() - t0:.0f} s", flush=True)
    dev = env.device
    task = env.tasks[0]
    goals = torch.full((n,), float("nan"), device=dev)
    why = torch.full((n,), -1, dtype=torch.long, device=dev)
    length = torch.zeros(n, device=dev)
    gmin_b = torch.full((n,), float("inf"), device=dev)        # pen_insert: closest approach to the inserted pose
    sock = task.socket_pos[:, :2].clone() if a.task == "pen_insert" else torch.zeros(n, 2, device=dev)
    pen0 = env.pen_pose()[0][:, :2].clone()
    steps, t0 = 0, time.time()
    # env.goal_dist is computed before the goal switch, so on the step that reaches A it is still the distance to A:
    # count insert-phase distances only from the step after the switch (was_b).
    was_b = torch.zeros(n, dtype=torch.bool, device=dev) if a.task == "pen_insert" else None
    while bool(goals.isnan().any()) and steps < a.max_steps:
        with torch.no_grad():
            act = player.get_normalized_action(obs["policy"], deterministic_actions=a.deterministic)
        obs, _, term, trunc, ex = env.step(act)
        steps += 1
        live = goals.isnan()
        if a.task == "pen_insert":
            gmin_b = torch.where(live & was_b & (task.phase == 1), torch.minimum(gmin_b, env.goal_dist), gmin_b)
            was_b = task.phase == 1
        done = (term | trunc) & live
        if bool(done.any()):
            fin = ex["episode_final"]
            goals = torch.where(done, fin["successes"].float(), goals)
            length = torch.where(done, torch.full_like(length, steps), length)
            for k, r in enumerate(REASONS):
                why = torch.where(done & fin[f"done_{r}"].bool() & (why < 0), torch.full_like(why, k), why)
    unfinished = goals.isnan()
    goals = torch.where(unfinished, env.successes.float(), goals)
    length = torch.where(unfinished, torch.full_like(length, steps), length)
    hoe = env.hand_of_env.long()
    labels = list(env.hand_set.labels)
    G, H = goals.cpu().numpy(), hoe.cpu().numpy()
    W = why.cpu().numpy()
    ins_goal = 2 if (a.task == "pen_insert" and cfg.pen_insert.pre_insert) else 1
    per = {}
    for h, lab in enumerate(labels):
        m = H == h
        g = G[m]
        row = {"goals_per_episode": float(g.mean()), "goals_sem": float(g.std() / max(1, len(g)) ** 0.5),
               "envs": int(m.sum()), "episode_steps": float(length.cpu().numpy()[m].mean()),
               "unfinished": float(unfinished.cpu().numpy()[m].mean()),
               **{f"done_{r}": float((W[m] == k).mean()) for k, r in enumerate(REASONS)}}
        if a.task == "pen_insert":
            row.update({"insert_rate": float((g >= ins_goal).mean()), "pre_insert_rate": float((g >= 1).mean()),
                        "goal_dist_min_in_insert_phase_mm": float(np.nanmean(np.where(np.isinf(gmin_b.cpu().numpy()[m]),
                                                                                     np.nan, gmin_b.cpu().numpy()[m]))) * 1000
                        if np.isfinite(gmin_b.cpu().numpy()[m]).any() else None})
        else:
            row["share_with_goal"] = float((g >= 1).mean())
        per[lab] = row
        print(f"[zs-insert] {lab}: {row['goals_per_episode']:.2f} goals/ep"
              + (f", insert {100 * row['insert_rate']:.1f}%, pre-insert {100 * row['pre_insert_rate']:.1f}%"
                 if a.task == "pen_insert" else ""), flush=True)
    overall = {"goals_per_episode": float(G.mean()), "envs": int(n), "steps": steps, "seconds": round(time.time() - t0),
               "peg": cfg.pen_insert.peg, "keypoints": cfg.pen.keypoints, "obs_keypoints": cfg.pen.obs_keypoints or cfg.pen.keypoints, **{f"done_{r}": float((W == k).mean()) for k, r in enumerate(REASONS)}}
    if a.task == "pen_insert":
        gb = gmin_b.cpu().numpy()
        overall.update({"insert_rate": float((G >= ins_goal).mean()), "pre_insert_rate": float((G >= 1).mean()),
                        "closest_to_B_median_mm": float(np.median(gb[np.isfinite(gb)])) * 1000 if np.isfinite(gb).any() else None,
                        "clearance_mm": cfg.pen_insert.clearance * 1000,
                        "pre_insert_tol_mm": (cfg.pen_insert.pre_insert_tolerance or cfg.goal.first_goal_tolerance) * 1000})
    out = C.OUT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}.json").write_text(json.dumps({"args": vars(a), "policy": policy, "overall": overall,
                                                    "per_design": per}, indent=1))
    np.savez(out / f"{a.tag}.npz", goals=G, hand=H, why=W, length=length.cpu().numpy(), socket_xy=sock.cpu().numpy(),
             pen_start_xy=pen0.cpu().numpy(), labels=np.array(labels), goal_dist_min_insert=gmin_b.cpu().numpy())
    print(f"[zs-insert] overall {json.dumps(overall)} -> {out / a.tag}.json", flush=True)


if __name__ == "__main__":
    main()
