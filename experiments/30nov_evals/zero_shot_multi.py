"""Zero-shot evaluation with every hand in ONE Isaac scene (30 Nov 2026, the user: "load multiple hands in one isaac sim").
experiments/14nov_analyze_v4/zero_shot_commercial.py boots one Kit process per hand (40-60 s each before any episode);
here one process per policy builds a multi:finger:<h1>+<h2>+... scene (each hand its own articulation, envs dealt
round-robin, --envs per hand), runs each env's FIRST episode with sampled (or --deterministic) actions, and splits the
same per-episode metrics by hand. Same results JSON as zero_shot_commercial.py (hand -> {policies: {label: metrics}}),
merged into --results.

    .venv_isaacsim/bin/python experiments/30nov_evals/zero_shot_multi.py --hands <h1> <h2> ... --policies v14/k5_allf:10 \
        [--envs 100] [--deterministic] --results <json>
"""
from __future__ import annotations

import argparse, json, os, sys, tempfile, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/14nov_analyze_v4")]
import zero_shot_commercial as zs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", nargs="+", required=True); ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--envs", type=int, default=100, help="envs per hand"); ap.add_argument("--seed", type=int, default=7400)
    ap.add_argument("--max-steps", type=int, default=30000); ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([]); la.headless = True
    app = AppLauncher(la).app  # noqa: F841
    try:
        res = run(args)
        out = Path(args.results); out.parent.mkdir(parents=True, exist_ok=True)
        allr = json.loads(out.read_text()) if out.exists() else {}
        for h, v in res.items():
            allr.setdefault(h, {"policies": {}})["policies"].update(v["policies"])
        out.write_text(json.dumps(allr, indent=1))
        print(f"[zero-shot-multi] -> {out}", flush=True)
    except Exception:
        import traceback; traceback.print_exc()
    os._exit(0)


def run(args) -> dict:
    import torch, yaml
    from omegaconf import OmegaConf
    import isaacsimenvs  # noqa: F401
    from coevolution.eval.rl_player import RlPlayer
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    pols = [zs.resolve(p) for p in args.policies]
    full = OmegaConf.to_container(OmegaConf.load(zs.hydra_cfg(pols[0]["train_run"])), resolve=True)
    env_d = full["env"]
    for k in ("observation_space", "state_space", "action_space"):
        env_d.pop(k, None)
    refs = [zs.hand_ref(h) for h in args.hands]
    ref = "multi:finger:" + "+".join(refs)
    cfg = InHandOlympicsEnvCfg(); cfg.from_dict(env_d)
    cfg.hand.robot_spec = ref; cfg.scene.num_envs = args.envs * len(refs)
    cfg.reset.stagger_initial_episodes = False; cfg.reset.table_safe = True
    cfg.log.group_stats = cfg.log.design_stats = False; cfg.seed = args.seed
    EnvCls = InHandOlympicsEnv
    if any(str(f).endswith("_hist") for f in cfg.obs.obs_list):          # v13 memory policies
        os.environ["ALLF_ON"] = "0"; sys.path.insert(0, str(REPO / "experiments/29nov_v13"))
        import memory_env; EnvCls = memory_env.MemoryAllFingersEnv
    t_boot = time.time()
    env = EnvCls(cfg)
    obs, _ = env.reset()
    print(f"[zero-shot-multi] {len(refs)} hands x {args.envs} envs in one scene, built in {time.time() - t_boot:.0f} s", flush=True)
    n, n_act = env.num_envs, env.action_space.shape[-1]
    hand_of = env.hand_of_env.long()
    out = {h: {"policies": {}} for h in args.hands}
    for p in pols:
        acfg = OmegaConf.to_container(OmegaConf.load(zs.hydra_cfg(p["train_run"])), resolve=True)["agent"]
        acfg["params"]["config"]["multi_gpu"] = False; acfg["params"]["network"]["robot_spec"] = ref
        f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); yaml.safe_dump({"train": acfg}, f); f.close()
        player = RlPlayer(obs["policy"].shape[-1], n_act, f.name, p["policy"], device=env.device, sapg_expl_coef=0.0, num_envs=n)
        obs, _ = env.reset()
        dev = env.device
        goals = torch.full((n,), float("nan"), device=dev)
        tip_min = torch.full((n,), float("inf"), device=dev); lift_max = torch.zeros(n, device=dev)
        goal_min = torch.full((n,), float("inf"), device=dev); live = torch.ones(n, dtype=torch.bool, device=dev)
        length = torch.zeros(n, device=dev); why = {r: torch.zeros(n, dtype=torch.bool, device=dev) for r in zs.REASONS}
        t0, steps = time.time(), 0
        while bool(goals.isnan().any()) and steps < args.max_steps:
            with torch.no_grad():
                act = player.get_normalized_action(obs["policy"], deterministic_actions=args.deterministic)
            obs, _, term, trunc, extras = env.step(act)
            pen_pos, _ = env.pen_pose()
            d_tip = (env.fingertips() - pen_pos.unsqueeze(1)).norm(dim=-1)
            d_tip = torch.where(env.tip_valid.bool(), d_tip, torch.full_like(d_tip, float("inf"))).amin(dim=1) \
                if hasattr(env, "tip_valid") else d_tip.amin(dim=1)
            tip_min = torch.where(live, torch.minimum(tip_min, d_tip), tip_min)
            lift_max = torch.where(live, torch.maximum(lift_max, pen_pos[:, 2] - env.pen_rest_height), lift_max)
            goal_min = torch.where(live, torch.minimum(goal_min, env.goal_dist), goal_min)
            live &= ~(term | trunc); steps += 1
            done = (term | trunc) & goals.isnan()
            if bool(done.any()):
                fin = extras["episode_final"]
                goals = torch.where(done, fin["successes"].float(), goals)
                length = torch.where(done, torch.full_like(length, steps), length)
                for r in zs.REASONS:
                    why[r] |= done & fin[f"done_{r}"].bool()
        unfinished = goals.isnan()
        goals = torch.where(unfinished, env.successes.float(), goals)
        for hi, h in enumerate(args.hands):
            m = hand_of == hi
            g = goals[m].cpu()
            out[h]["policies"][p["label"] + (":mean" if args.deterministic else "")] = {
                "goals_per_episode": float(g.mean()), "goals_sem": float(g.std() / max(1, len(g)) ** 0.5),
                "share_with_goal": float((g >= 1).float().mean()), "max_goals": float(g.max()),
                "episode_steps": float(torch.where(unfinished, float(steps), length)[m].mean()),
                "unfinished": float(unfinished[m].float().mean()),
                **{f"done_{r}": float(why[r][m].float().mean()) for r in zs.REASONS},
                "tip_to_pen_min_mm": float(tip_min[m].mean()) * 1000, "pen_lift_max_mm": float(lift_max[m].mean()) * 1000,
                "share_lifted_2cm": float((lift_max[m] > 0.02).float().mean()), "goal_dist_min_mm": float(goal_min[m].mean()) * 1000,
                "envs": int(m.sum()), "evaluator": "zero_shot_multi"}
            print(f"[zero-shot-multi] {p['label']} {h}: {float(g.mean()):.2f} goals/ep ({100 * float((g >= 1).float().mean()):.0f}% >= 1)", flush=True)
        print(f"[zero-shot-multi] {p['label']}: {steps} steps in {time.time() - t0:.0f} s", flush=True)
    return out


if __name__ == "__main__":
    main()
