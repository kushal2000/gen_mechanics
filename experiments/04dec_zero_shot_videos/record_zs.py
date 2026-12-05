"""Record zero-shot episodes of a co-evolution policy on one calibrated commercial hand, for an offline (Blender)
re-render (4 Dec 2026). No rendering here: physics only, --envs parallel episodes.

Same env as every transfer eval / render_episodes.py: the generation's training env config, the hand loaded as
multi:finger:<calibrated spec>, the all-fingers gate off, SAPG leader block (coef 0), SAMPLED actions (--deterministic: the policy mean, used for every video since 4 Dec), table-safe
resets, no stagger. Every finished episode goes into summary.json (goals, end reason, length, pen lift) -- the base
rate the chosen clips must be read against. The --keep best episodes (most goals, then longest; or --rank lift: most
goals, then the highest sustained pen lift, for Dex3) are saved one npz each:

  t (T,) s from the episode start, at the policy rate (dt = 1/60 s)
  body_names (B,), body_pos (T,B,3), body_quat (T,B,4 wxyz)   world poses of every articulation link (env origin
        subtracted; the table top is at z = table_top). Links merged away by the URDF importer (fixed joints, e.g.
        Allegro's *_tip) are not bodies: place them from their parent with the URDF's fixed-joint origin.
  joint_names (J,), joint_pos (T,J)                           the same state as joint angles (wrist joints first)
  pen_pos (T,3), pen_quat (T,4)                               the pen (pen_shape, pen_length, pen_diameter)
  goal_pos (T,3), goal_quat (T,4)                             the current goal pose (a ghost pen there)
  goals (T,) running goal count; goal_steps: the steps at which a goal was reached (the goal pose jumps there)
  table_top, table_size, table_pos                            the table cuboid
  meta (json string)                                          hand, urdf, generation, episode, goals, end reason, ...

    OMNI_KIT_ACCEPT_EULA=YES .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/record_zs.py \
        --gen 23 --hand debug_outputs/recentre_03dec/cal2/wuji2_gkc2.spec.json --name wuji
Writes experiments/04dec_zero_shot_videos/replays/<name>_gen<G>/.
"""
from __future__ import annotations

import argparse, json, os, sys, tempfile, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REASONS = ("max_successes", "timeout", "dropped", "fell", "away", "off_course")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="debug_outputs/coevolve/v15/evo_xsec"); ap.add_argument("--gen", type=int, required=True)
    ap.add_argument("--hand", required=True, help="a calibrated spec.json")
    ap.add_argument("--name", required=True, help="short tag, e.g. wuji")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--episodes", type=int, default=128, help="finished episodes to collect")
    ap.add_argument("--max-steps", type=int, default=12000)
    ap.add_argument("--keep", type=int, default=6)
    ap.add_argument("--rank", default="goals", choices=("goals", "lift"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true",
                    help="the policy mean (zero_shot_multi.py --deterministic): the videos' setting since 4 Dec (smoother); "
                         "the paper's numbers stay sampled")
    ap.add_argument("--env", default="base", choices=("base", "allfingers"),
                    help="allfingers: the v12+ training env (all-fingers gate, ALLF_* from the run's config.json) -- the "
                         "in-distribution setting for the run's own designs (frontier videos, 4 Dec); base: the zero-shot "
                         "transfer setting (gate off)")
    ap.add_argument("--out-root", default=str(HERE / "replays"), help="replays go to <out-root>/<name>_gen<G>/")
    ap.add_argument("--first-only", action="store_true",
                    help="count only each env's FIRST episode and stop once every env has finished one (an unbiased "
                         "sample: --episodes is then ignored, the sample is --envs episodes)")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    run = (REPO / a.run).resolve()
    S = json.loads((run / "state.json").read_text())
    tr = Path(S["train_runs"][str(a.gen)]); tr = tr if tr.is_absolute() else REPO / tr
    hyd = tr / ".hydra/config.yaml" if (tr / ".hydra/config.yaml").exists() else tr / "rank_0/.hydra/config.yaml"
    out = Path(a.out_root) / f"{a.name}_gen{a.gen}"
    out.mkdir(parents=True, exist_ok=True)

    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([]); la.headless = True
    app = AppLauncher(la).app  # noqa: F841
    import numpy as np, torch, yaml
    from omegaconf import OmegaConf
    import isaacsimenvs  # noqa: F401
    from coevolution.eval.rl_player import RlPlayer
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    if a.env == "allfingers":
        C = json.loads((run / "config.json").read_text())
        os.environ.update(ALLF_ON=str(C.get("allf_on", 1)), ALLF_DIST=str(C.get("allf_dist", 0.02)),
                          ALLF_WINDOW=str(C.get("allf_window", 1.0)), ALLF_GUIDE="0")
        sys.path.insert(0, str(REPO / "experiments/28nov_all_fingers"))
        from allfingers_env import AllFingersOlympicsEnv as InHandOlympicsEnv  # noqa: F811
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg

    ref = f"multi:finger:{a.hand}"
    full = OmegaConf.to_container(OmegaConf.load(hyd), resolve=True)
    env_d = full["env"]
    for k in ("observation_space", "state_space", "action_space"):
        env_d.pop(k, None)
    cfg = InHandOlympicsEnvCfg(); cfg.from_dict(env_d)
    cfg.hand.robot_spec = ref; cfg.scene.num_envs = a.envs
    cfg.reset.stagger_initial_episodes = False; cfg.reset.table_safe = True
    cfg.log.group_stats = cfg.log.design_stats = False
    cfg.seed = a.seed
    env = InHandOlympicsEnv(cfg)
    obs, _ = env.reset()
    acfg = full["agent"]; acfg["params"]["config"]["multi_gpu"] = False; acfg["params"]["network"]["robot_spec"] = ref
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({"train": acfg}, f)
    player = RlPlayer(obs["policy"].shape[-1], env.action_space.shape[-1], f.name, str(run / f"gen_{a.gen:04d}/policy.pth"),
                      device=env.device, sapg_expl_coef=0.0, num_envs=a.envs)
    torch.manual_seed(a.seed)
    N, o = env.num_envs, env.scene.env_origins
    # the hand's own articulation (a multi:finger: wrapper exposes slot names; its arts[0] has the URDF link names)
    art = env.robot.arts[0] if hasattr(env.robot, "arts") else env.robot
    assert art.data.body_pos_w.shape[0] == N
    body_names = list(art.body_names)
    joint_names = list(art.joint_names)
    print(f"[rec] {len(body_names)} bodies {body_names}", flush=True)
    print(f"[rec] {len(joint_names)} joints", flush=True)

    def snap():
        d = art.data
        return torch.cat([(d.body_pos_w - o[:, None]).reshape(N, -1), d.body_quat_w.reshape(N, -1), d.joint_pos,
                          env.pen.data.root_pos_w - o, env.pen.data.root_quat_w, env.goal_pos, env.goal_quat,
                          env.successes.float()[:, None]], 1).detach().cpu()
    rec = [snap()]
    start, eps, step, t0 = [0] * N, [], 0, time.time()
    seen = [False] * N
    while ((not all(seen)) if a.first_only else len(eps) < a.episodes) and step < a.max_steps:
        with torch.no_grad():
            act = player.get_normalized_action(obs["policy"], deterministic_actions=a.deterministic)
        obs, _, term, trunc, extras = env.step(act); step += 1
        rec.append(snap())
        done = (term | trunc).nonzero(as_tuple=True)[0].tolist()
        if done:
            fin = extras["episode_final"]
            for i in done:
                if a.first_only and seen[i]:
                    start[i] = step; continue
                seen[i] = True
                g = int(float(fin["successes"][i])); why = next((r for r in REASONS if bool(fin[f"done_{r}"][i])), "?")
                eps.append({"id": len(eps), "env": i, "first": start[i], "last": step - 1, "goals": g, "ended": why,
                            "seconds": round((step - start[i]) * float(env.step_dt), 2)})
                start[i] = step
        if step % 500 == 0:
            print(f"[rec] step {step}: {len(eps)} episodes, {time.time() - t0:.0f} s", flush=True)
    R = torch.stack(rec).numpy()                                       # (steps+1, N, D)
    B, J = len(body_names), R.shape[-1] - len(body_names) * 7 - 3 - 4 - 3 - 4 - 1
    c = np.cumsum([0, 3 * B, 4 * B, J, 3, 4, 3, 4, 1])
    part = lambda k: R[..., c[k]:c[k + 1]]                              # noqa: E731
    top = float(cfg.table.top_height)
    for e in eps:
        z = part(3)[e["first"]:e["last"] + 1, e["env"], 2] - top
        e["pen_lift_m"] = round(float(np.sort(z)[-max(1, len(z) // 4):].mean()), 4)
    goals = np.array([e["goals"] for e in eps])
    key = (lambda e: (e["goals"], e["pen_lift_m"])) if a.rank == "lift" else (lambda e: (e["goals"], e["seconds"]))
    chosen = sorted(eps, key=key, reverse=True)[:a.keep]
    pen = cfg.pen
    for rank, e in enumerate(chosen):
        sl = slice(e["first"], e["last"] + 1); i = e["env"]
        g = part(7)[sl, i, 0].astype(np.int32)
        meta = {"hand": a.hand, "name": a.name, "urdf": json.loads((REPO / a.hand).read_text())["urdf"],
                "run": a.run, "generation": a.gen, "policy": str(run / f"gen_{a.gen:04d}/policy.pth"), "seed": a.seed,
                "rank": rank + 1, **e, "dt": float(env.step_dt), "actions": "deterministic (policy mean)" if a.deterministic else "sampled", "sapg_expl_coef": 0.0}
        fn = out / f"{a.name}_gen{a.gen}_ep{e['id']:03d}_{e['goals']}goals.npz"
        np.savez_compressed(
            fn, t=np.arange(e["last"] - e["first"] + 1) * float(env.step_dt),
            body_names=np.array(body_names), body_pos=part(0)[sl, i].reshape(-1, B, 3),
            body_quat=part(1)[sl, i].reshape(-1, B, 4), joint_names=np.array(joint_names), joint_pos=part(2)[sl, i],
            pen_pos=part(3)[sl, i], pen_quat=part(4)[sl, i],
            goal_pos=part(5)[sl, i], goal_quat=part(6)[sl, i], goals=g,
            goal_steps=np.nonzero(np.diff(g) > 0)[0] + 1, table_top=top, table_size=np.array(cfg.table.size),
            table_pos=np.array([0.0, 0.0, top - cfg.table.size[2] / 2]), pen_shape=pen.shape, pen_length=pen.length,
            pen_diameter=pen.diameter, meta=json.dumps(meta))
        e["npz"] = fn.name
        print(f"[rec] saved {fn.name} ({e['seconds']} s, ended {e['ended']})", flush=True)
    summ = {"hand": a.hand, "name": a.name, "generation": a.gen, "seed": a.seed, "deterministic": a.deterministic, "envs": N, "env": a.env,
            "first_only": a.first_only, "episodes": len(eps),
            "goals_per_episode": round(float(goals.mean()), 3), "share_with_goal": round(float((goals > 0).mean()), 3),
            "goal_histogram": {int(k): int((goals == k).sum()) for k in np.unique(goals)},
            "chosen": chosen, "all_episodes": eps}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"[rec] {a.name} gen {a.gen}: {summ['goals_per_episode']} goals/ep, {summ['share_with_goal']:.0%} >= 1 goal, "
          f"max {goals.max()} over {len(eps)} episodes ({time.time() - t0:.0f} s) -> {out}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
