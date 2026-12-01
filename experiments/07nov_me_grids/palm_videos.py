"""Videos of policies on hands, the view following the palm: one MP4 per clip, plus grid videos.

    # 1. the plan (no simulator): which policy, hands and tasks to film, from the score files
    .venv_isaacsim/bin/python experiments/07nov_me_grids/palm_videos.py plan --out <dir>/plan.json
    # 2. one headless simulator per plan entry (one policy, its hands): each clip's rollout to <dir>/<group>/<name>.json
    .venv_isaacsim/bin/python experiments/07nov_me_grids/palm_videos.py record --plan <dir>/plan.json --entry K
    # 3. CPU: each clip JSON -> MP4 (render_videos.py's mesh rasteriser); then the grids
    .venv_isaacsim/bin/python experiments/07nov_me_grids/palm_videos.py render --plan <dir>/plan.json
    .venv_isaacsim/bin/python experiments/07nov_me_grids/palm_videos.py grid --plan <dir>/plan.json

Why not an Isaac camera: since the driver went to 620.70.10 (14 Nov) Isaac Sim 5.1 segfaults in rtx.scenedb when
cameras are enabled (a bare AppLauncher(enable_cameras=True) crashes; every L40S node and valentine checked, 1 Dec).
Headless physics is unaffected, so the rollout is recorded in Isaac and drawn offline.

The env is built as eval_hands.py builds it (the training run's own env and agent config, a ``multi:template:``
scene of the entry's hands, the checkpoint's policy, sampled actions, no staggered starts), except that it keeps the
training run's task list and pins every env to the clip's task with ``env.forced_task`` (one simulator per policy
rather than per task; the policy's task one-hot is the same either way), and the goal cap is raised to 1000 so a clip
is not cut short. One env per hand; each clip resets the scene and records its hand's env. Episodes that end inside
a clip auto-reset, as in training. Drawing: links coloured by joint kind (flexion blue, abduction red, palm grey),
the pen orange with a red tip, the goal a translucent green pen, a patch of table; captions give policy, task, hand,
why it was picked, goals this episode, episode number and goals over the clip.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DBG = REPO / "debug_outputs/me_grids"
CAMP = DBG / "campaign_ptn"
TASK_LABEL = {"pen_spin": "spin", "pen_lift": "lift", "pen_flip_air": "flip in air", "pen_repose": "repose"}


# ----------------------------------------------------------------------------------------------------- plan
def campaign_policy(rule: str, gen: int) -> tuple[str, str]:
    run = CAMP / rule
    tr = json.loads((run / "state.json").read_text())["train_runs"][str(gen)]
    return str(run / f"gen_{gen:04d}/policy.pth"), tr


def make_plan(out: Path) -> list:
    tasks = json.loads((CAMP / "mome_cap_lp/tasks.json").read_text())
    plan = []

    # 1. Wuji zero-shot: canon hand (and the vendor hand, lift, as contrast) under campaign policies.
    wman = json.loads((DBG / "wuji_canon/manifest.json").read_text())

    def wuji_score(rule, gen, task, spec):
        return json.loads((DBG / f"eval_wuji/{rule}_g{gen}/{task}.json").read_text())["hands"][spec]["goals_per_episode"]
    spec_of = {h["id"]: h["spec"] for h in wman["hands"]}
    for rule, gen, clips in (("mome_lpw", 10, [("wuji2_canon", "pen_lift"), ("wuji2_canon", "pen_flip_air"),
                                               ("wuji2_canon", "pen_repose"), ("wuji2_vendor", "pen_lift")]),
                             ("rnd_lpw", 5, [("wuji2_canon", "pen_spin")])):
        ck, tr = campaign_policy(rule, gen)
        hands = sorted({h for h, _ in clips})
        plan.append({"group": "wuji", "policy": f"{rule} gen {gen}", "checkpoint": ck, "train_run": tr,
                     "grid": wman["grid"], "hands": [{"id": h, "spec": spec_of[h]} for h in hands],
                     "clips": [{"name": f"{h}_{t}_{rule}_g{gen}", "hand": h, "task": t,
                                "note": f"zero-shot; eval {wuji_score(rule, gen, t, spec_of[h]):.2f} goals/ep"}
                               for h, t in clips]})

    # 2. Ours (mome_cap_lp, gen 11 policy): the best hand per task by the gen's training labels (labels.json, from
    #    coevolve_mo.labels_from_logs: mean goals per task over the last quarter of training; >= 5 episodes; ties by
    #    episode count).
    rule, gen = "mome_cap_lp", 11
    gd = CAMP / rule / f"gen_{gen:04d}"
    labels = json.loads((gd / "labels.json").read_text())
    man = json.loads((gd / "manifest.json").read_text())
    spec_of = {h["id"]: h["spec"] for h in man["hands"]}
    picks = []
    for t, task in enumerate(tasks):
        rows = [(v[0][t], v[1][t], h) for h, v in labels.items() if v[0][t] is not None and v[1][t] >= 5]
        g, n, h = max(rows)
        picks.append((task, h, g, n))
    ck, tr = campaign_policy(rule, gen)
    plan.append({"group": "ours_mome_cap_lp", "policy": f"{rule} gen {gen}", "checkpoint": ck, "train_run": tr,
                 "grid": man["grid"], "hands": [{"id": h, "spec": spec_of[h]} for h in dict.fromkeys(p[1] for p in picks)],
                 "clips": [{"name": f"{task}_{h}", "hand": h, "task": task,
                            "note": f"training-label pick: {g:.1f} goals/ep over {n} train eps"}
                           for task, h, g, n in picks]})

    # 3. EvoDex: the latest generation with scores.json, its best design, its own controller, all tasks.
    ev = DBG / "evodex/evodex"
    gdir = sorted(p.parent for p in ev.glob("gen_*/scores.json"))[-1]
    best = json.loads((gdir / "scores.json").read_text())[0]
    d = gdir / f"d_{best['id']}"
    man = json.loads((d / "manifest.json").read_text())
    plan.append({"group": "evodex", "policy": f"EvoDex {gdir.name} own controller", "checkpoint": str(d / "policy.pth"),
                 "train_run": (d / "train_run.txt").read_text().strip(), "grid": man["grid"],
                 "hands": [{"id": h["id"], "spec": h["spec"]} for h in man["hands"]],
                 "clips": [{"name": f"{task}_{best['id']}", "hand": best["id"], "task": task,
                            "note": f"EvoDex best of {gdir.name}; its eval {best['goals'][t]:.2f} goals/ep"}
                           for t, task in enumerate(tasks)]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=1))
    for k, e in enumerate(plan):
        print(k, e["group"], e["policy"], [(c["hand"], c["task"], c["note"]) for c in e["clips"]])
    return plan


# ----------------------------------------------------------------------------------------------------- record
def record(args) -> None:
    """Headless Isaac Sim (physics only: the RTX renderer crashes at startup on driver 620.70.10, 1 Dec), one JSON
    per clip: per frame the hand's joint names and positions, the palm, pen and goal poses (env frame, xyzw) and the
    goals so far; plus the episode log. The format of record_rollouts.py, so render_videos.py's Hand draws it."""
    sys.path.insert(0, str(REPO))
    plan_path = Path(args.plan)
    entry = json.loads(plan_path.read_text())[args.entry]
    out = Path(args.out_dir or plan_path.parent) / entry["group"]
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / f"_entry{args.entry}_manifest.json"     # spec_names() wants a *manifest.json
    man_path.write_text(json.dumps({"generation": 0, "grid": entry["grid"], "hands": entry["hands"]}, indent=1))

    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    a, _ = lp.parse_known_args([])
    a.headless = True
    app = AppLauncher(a).app  # noqa: F841

    import torch
    import yaml
    from omegaconf import OmegaConf

    import isaacsimenvs  # noqa: F401
    from coevolution.eval.rl_player import RlPlayer
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg

    hydra = next(Path(entry["train_run"]).rglob(".hydra/config.yaml"))
    full = OmegaConf.to_container(OmegaConf.load(hydra), resolve=True)
    env_d = full["env"]
    for k in ("observation_space", "state_space", "action_space"):
        env_d.pop(k, None)
    ref = f"multi:template:{man_path}"
    cfg = InHandOlympicsEnvCfg()
    cfg.from_dict(env_d)
    cfg.hand.robot_spec = ref
    cfg.scene.num_envs = len(entry["hands"])
    cfg.reset.stagger_initial_episodes = False
    cfg.log.design_stats = False             # never write into the training run's per-episode records
    cfg.goal.max_successes = 1000            # a clip is not cut at the training cap
    cfg.seed = args.seed
    env = InHandOlympicsEnv(cfg)
    if [s.name for s in env.hand_set.specs] != [h["spec"] for h in entry["hands"]]:
        raise RuntimeError("the scene's hands are not the entry's, in order")
    task_names = [t.name for t in env.tasks]
    obs, _ = env.reset()
    acfg = full["agent"]
    acfg["params"]["config"]["multi_gpu"] = False
    acfg["params"]["network"]["robot_spec"] = ref
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({"train": acfg}, f)
    player = RlPlayer(obs["policy"].shape[-1], env.action_space.shape[-1], f.name, entry["checkpoint"],
                      device=env.device, sapg_expl_coef=0.0, num_envs=env.num_envs)
    hand_of_env = env.hand_of_env.long().tolist()
    hand_ids = [h["id"] for h in entry["hands"]]
    dt = float(env.step_dt)
    steps = int(round(args.seconds / dt))
    stride = max(1, int(round(1.0 / (args.fps * dt))))
    print(f"[record] {entry['group']} / {entry['policy']}: {len(entry['clips'])} clips, {steps} steps each, "
          f"step_dt {dt:.4f}, every {stride}th step", flush=True)

    def q4(t):                                     # wxyz -> xyzw
        t = t.tolist()
        return [t[1], t[2], t[3], t[0]]
    reasons = ("max_successes", "timeout", "dropped", "fell", "away", "off_course")
    for clip in entry["clips"]:
        dest = out / f"{clip['name']}.json"
        e = hand_of_env.index(hand_ids.index(clip["hand"]))
        env.forced_task = task_names.index(clip["task"])
        torch.manual_seed(args.seed)
        obs, _ = env.reset()
        player.reset()
        assert int(env.task_id[e]) == env.forced_task
        names = list(env.robot.real_joint_names(e))
        slots = env.robot.real_slots(e)
        o = env.scene.env_origins[e]
        frames, ep_log, episode, done_goals, t0 = [], [], 1, 0, time.time()
        with torch.no_grad():
            for t in range(steps):
                if t % stride == 0:
                    pen_pos, pen_quat = env.pen_pose()
                    now = int(env.successes[e].item())
                    frames.append({"q": env.robot.data.joint_pos[e][slots].tolist(),
                                   "palm": (env.robot.data.body_pos_w[e, env.palm_body] - o).tolist()
                                           + q4(env.robot.data.body_quat_w[e, env.palm_body]),
                                   "pen": pen_pos[e].tolist() + q4(pen_quat[e]),
                                   "goal": env.goal_pos[e].tolist() + q4(env.goal_quat[e]),
                                   "goals": now, "episode": episode, "total": done_goals + now,
                                   "prev": ep_log[-1] if ep_log else None})
                act = player.get_normalized_action(obs["policy"], deterministic_actions=False)
                obs, _, term, trunc, extras = env.step(act)
                if bool(term[e] | trunc[e]):
                    fin = extras["episode_final"]
                    g = int(fin["successes"][e].item())
                    why = [r for r in reasons if f"done_{r}" in fin and bool(fin[f"done_{r}"][e])]
                    ep_log.append([g, why[0] if why else "?"])
                    done_goals += g
                    episode += 1
        total = done_goals + int(env.successes[e].item())
        ep_log.append([int(env.successes[e].item()), "running at clip end"])
        dest.write_text(json.dumps({
            "name": clip["name"], "group": entry["group"], "policy": entry["policy"], "hand": clip["hand"],
            "task": clip["task"], "note": clip["note"], "fps": round(1.0 / (stride * dt)),
            "pen": {"length": cfg.pen.length, "diameter": cfg.pen.diameter},
            "table_top": float(cfg.table.top_height), "goals_in_clip": total, "episodes": ep_log,
            "rollouts": [{"label": clip["hand"], "spec": entry["hands"][hand_ids.index(clip["hand"])]["spec"],
                          "names": names, "frames": frames}]}))
        print(f"[record] {clip['name']}: {total} goals over the clip, episodes {ep_log}, {time.time() - t0:.0f} s "
              f"wall -> {dest}", flush=True)
    print(f"[record] wrote {out}", flush=True)
    os._exit(0)          # Kit can hang on a clean close


# ----------------------------------------------------------------------------------------------------- render
def render_one(paths) -> str:
    """One clip JSON -> MP4 on the CPU (render_videos.py's mesh rasteriser and oblique view), the view centred on the
    palm-pen midpoint every frame (smoothed), a patch of table under it, the goal as a translucent green pen."""
    src, dst = paths
    sys.path[:0] = [str(REPO), str(REPO / "experiments/07nov_me_grids")]
    import imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import render_videos as rv
    d = json.loads(Path(src).read_text())
    r = d["rollouts"][0]
    hand = rv.Hand(r["spec"])
    L, D = d["pen"]["length"], d["pen"]["diameter"]
    top = d.get("table_top", r["frames"][0]["pen"][2] - D / 2)
    fig = plt.figure(figsize=(6.4, 6.4), dpi=100, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 0.86))
    tax = fig.add_axes((0, 0.86, 1, 0.14)); tax.set_axis_off()
    writer = imageio.get_writer(dst, fps=d["fps"], codec="libx264", quality=7, macro_block_size=8)
    c = None
    task = TASK_LABEL.get(d["task"], d["task"])
    for fr in r["frames"]:
        palm, pen = np.asarray(fr["palm"][:3]), np.asarray(fr["pen"][:3])
        target = 0.5 * (palm + pen)
        c = target if c is None else c + 0.25 * (target - c)        # follow, without jitter
        ax.cla(); ax.set_axis_off(); tax.cla(); tax.set_axis_off()
        g = np.array([[c[0] - .4, c[1] - .4, top], [c[0] + .4, c[1] - .4, top], [c[0] + .4, c[1] + .4, top],
                      [c[0] - .4, c[1] + .4, top]])
        rv.draw(ax, np.stack([g[[0, 1, 2]], g[[0, 2, 3]]]), np.array([[0.88, 0.87, 0.84]] * 2), z=0)
        gt, gtip = rv.box_tris(L, D, fr["goal"])
        rv.draw(ax, gt, np.where(gtip[:, None], [0.2, 0.7, 0.3], [0.3, 0.8, 0.4]), alpha=0.35, z=1)
        pt, ptip = rv.box_tris(L, D, fr["pen"])
        HT, HC = hand.tris(r["names"], fr["q"], fr["palm"])
        rv.draw(ax, np.concatenate([pt, HT]),
                np.concatenate([np.where(ptip[:, None], [0.86, 0.16, 0.16], [0.93, 0.6, 0.1]), HC]), z=2)
        cx, cy = c @ rv.RIGHT * 1000, c @ rv.UP * 1000
        ax.set_xlim(cx - 190, cx + 190); ax.set_ylim(cy - 190, cy + 190); ax.set_aspect("equal")
        prev = f"   (prev ep: {fr['prev'][0]} goals, {fr['prev'][1]})" if fr.get("prev") else ""
        tax.text(0.015, 0.78, f"{d['policy']}  ·  {task}", fontsize=12, fontweight="semibold", va="center")
        tax.text(0.015, 0.45, f"hand {d['hand']}   ·   {d['note']}", fontsize=8.5, color="#444", va="center")
        tax.text(0.015, 0.14, f"goals this episode: {fr['goals']}   episode {fr['episode']}   clip total "
                 f"{fr['total']}{prev}", fontsize=9, color="#a0522d", va="center")
        fig.canvas.draw()
        writer.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    writer.close()
    plt.close(fig)
    return dst


def render(args) -> None:
    from multiprocessing import Pool
    root = Path(args.out_dir or Path(args.plan).parent)
    clips = [(e["group"], c["name"]) for e in json.loads(Path(args.plan).read_text()) for c in e["clips"]]
    srcs = [root / g / f"{n}.json" for g, n in clips if (root / g / f"{n}.json").exists()]   # the plan's clips only
    jobs = [(str(p), str(p.with_suffix(".mp4"))) for p in srcs if args.force or not p.with_suffix(".mp4").exists()]
    with Pool(min(args.workers, max(1, len(jobs)))) as pool:
        for o in pool.imap_unordered(render_one, jobs):
            print("[render]", o, flush=True)


# ----------------------------------------------------------------------------------------------------- grid
def grid(args) -> None:
    import imageio
    import numpy as np
    plan_path = Path(args.plan)
    root = Path(args.out_dir or plan_path.parent)
    groups = {}
    for e in json.loads(plan_path.read_text()):
        groups.setdefault(e["group"], []).extend(c["name"] for c in e["clips"])
    for g, names in groups.items():
        paths = [root / g / f"{n}.mp4" for n in names if (root / g / f"{n}.mp4").exists()]
        if len(paths) < 2:
            print(f"[grid] {g}: {len(paths)} clips, skipped")
            continue
        clips = [imageio.mimread(p, memtest=False) for p in paths]
        cols = 2 if len(clips) <= 4 else 3
        h, w = clips[0][0].shape[:2]
        n = min(len(c) for c in clips)
        rows = -(-len(clips) // cols)
        frames = []
        for i in range(n):
            canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
            for k, c in enumerate(clips):
                r, q = divmod(k, cols)
                canvas[r * h:(r + 1) * h, q * w:(q + 1) * w] = np.asarray(c[i])[..., :3]
            frames.append(canvas)
        dest = root / g / "grid.mp4"
        imageio.mimwrite(dest, frames, fps=args.fps, quality=8, macro_block_size=None)
        print(f"[grid] {g}: {[p.name for p in paths]} -> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", default=str(DBG / "videos/plan.json"))
    f = sub.add_parser("record")
    f.add_argument("--plan", default=str(DBG / "videos/plan.json"))
    f.add_argument("--entry", type=int, required=True)
    f.add_argument("--clips", nargs="*", default=None, help="record only these clip names of the entry")
    f.add_argument("--out-dir", default=None)
    f.add_argument("--seconds", type=float, default=20.0)
    f.add_argument("--fps", type=int, default=30)
    f.add_argument("--seed", type=int, default=0)
    rr = sub.add_parser("render")
    rr.add_argument("--plan", default=str(DBG / "videos/plan.json"))
    rr.add_argument("--out-dir", default=None)
    rr.add_argument("--workers", type=int, default=8)
    rr.add_argument("--force", action="store_true")
    g = sub.add_parser("grid")
    g.add_argument("--plan", default=str(DBG / "videos/plan.json"))
    g.add_argument("--out-dir", default=None)
    g.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    if args.cmd == "plan":
        make_plan(Path(args.out))
    elif args.cmd == "record":
        if args.clips:
            orig = args.plan
            plan = json.loads(Path(orig).read_text())
            plan[args.entry]["clips"] = [c for c in plan[args.entry]["clips"] if c["name"] in args.clips]
            tmp = Path(tempfile.gettempdir()) / f"palm_videos_plan_{args.entry}_subset_{os.getpid()}.json"
            tmp.write_text(json.dumps(plan))
            args.plan, args.out_dir = str(tmp), args.out_dir or str(Path(orig).parent)
        record(args)
    elif args.cmd == "render":
        render(args)
    else:
        grid(args)


if __name__ == "__main__":
    main()
