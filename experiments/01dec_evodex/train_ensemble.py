"""One GPU's share of an EvoDex-style generation (1 Dec 2026): E designs (a multi:template manifest), each trained FROM
SCRATCH by its own MLP policy in one batched ensemble (ensemble_ppo.py), on the v15 environment exactly as v15/evo_xsec
trains it (XSectionOlympicsEnv: all-fingers rule + finger cross-section randomisation; pen repose v2, wrist 0.1 m/s, fixed
joint range, EMA; experiments/30nov_v15_evo/coevolve_v15e.sub's env settings). Envs are grouped per design through the
env's hand_of_env (equal counts asserted), so every [E, n, ...] batch is one design per row. The env's per-episode design
stats are kept on (design_stats/ in the run dir) -- the driver's fitness reads them, as v15's labels do.

    OMNI_KIT_ACCEPT_EULA=YES python experiments/01dec_evodex/train_ensemble.py --headless --manifest <gen>/p0_manifest.json \
        --run-dir <gen>/p0 [--envs-per-design 2048 --updates 977 --horizon 16 --seed 100 --wandb-project evodex_v15]

Outputs in --run-dir: policies/<design id>.pt (one design's actor / critic / normalisers / action mask), design_stats/,
train_summary.json (per-design curves, lr, KL, std, throughput)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TASK = "GenMech-InHandOlympics-XSection-v0"
OBS = ("[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,"
       "joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot]")
STATE = ("[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,"
         "joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot,object_keypoints_rel_joint,"
         "palm_keypoints,ee_pos,ee_rot,ee_vel,object_rot,fingertip_pos_rel_palm,closest_keypoint_max_dist,"
         "closest_fingertip_dist,progress,successes,reward]")
ARM_LOCKED = (3, 4, 5)                     # wrist rotation dims: wrist_max_speed_ang = 0 (v15), masked as v15's network does


def env_overrides(manifest: str, num_envs: int, seed: int) -> list[str]:
    """v15e's hydra env settings (coevolve_v15e.sub ENV + olympics_mgpu_xsec.sub), group logging off (one design per row)."""
    return ["env.task.names=[pen_repose]", "env.reset.finger_pos_fraction=1.0", "env.reward.keypoint_reward=best_so_far",
            "env.pen.shape=box", f"env.hand.robot_spec=multi:template:{manifest}", f"env.scene.num_envs={num_envs}",
            f"agent.params.seed={seed}",
            "env.goal.first_goal_tolerance=0.03", "env.pen_repose.random_first_goal=True", "env.pen_repose.goal_sampling=uniform",
            "env.action.wrist_max_speed_ang=0.0", "env.action.wrist_max_speed_lin=0.1", "env.action.finger_target=home",
            "env.action.use_action_delay=False", "env.reset.table_safe=True", f"env.obs.obs_list={OBS}",
            f"env.obs.state_list={STATE}", "env.log.group_stats=False", "env.log.design_stats=True",
            "env.obs.fixed_joint_range_deg=[-30.0,90.0]", "env.action.fixed_finger_range_deg=[-30.0,90.0]"]


def main() -> None:
    from isaaclab.app import AppLauncher
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--run-dir", required=True)
    ap.add_argument("--envs-per-design", type=int, default=2048); ap.add_argument("--updates", type=int, default=977)
    ap.add_argument("--horizon", type=int, default=16); ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=8192); ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--wandb-project", default=""); ap.add_argument("--wandb-name", default=""); ap.add_argument("--wandb-group", default="")
    AppLauncher.add_app_launcher_args(ap)
    a, _ = ap.parse_known_args()
    run_dir = Path(a.run_dir).resolve(); run_dir.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(a.manifest).read_text()); E = len(man["hands"])
    if man.get("envs_per_design"):                  # latent mode (1 Dec): the GPU's env budget split over its valid designs
        a.envs_per_design = int(man["envs_per_design"])
    N = E * a.envs_per_design
    os.environ.setdefault("ALLF_ON", "1"); os.environ.setdefault("ALLF_DIST", "0.02"); os.environ.setdefault("ALLF_WINDOW", "1.0")
    os.environ.setdefault("ALLF_GUIDE", "0")                         # v15e's all-fingers settings (its config.json)
    sys.argv = [sys.argv[0]] + env_overrides(str(Path(a.manifest).resolve().relative_to(REPO)) if Path(a.manifest).resolve().is_relative_to(REPO) else a.manifest, N, a.seed)
    app = AppLauncher(a).app

    import gymnasium as gym
    import numpy as np
    import torch
    sys.path[:0] = [str(REPO / "experiments/30nov_v15"), str(REPO / "experiments/28nov_all_fingers"), str(REPO), str(HERE)]
    import isaacsimenvs  # noqa: F401
    from coevolution.utils.hydra_utils import hydra_task_config_with_yaml
    from ensemble_ppo import EnsembleAdam, EnsembleAgent, PPOCfg
    CFG = REPO / "coevolution" / "cfg" / "train"
    gym.register(id=TASK, entry_point="xsection_env:XSectionOlympicsEnv", order_enforce=False, disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": "isaacsimenvs.inhand_olympics.env_cfg:InHandOlympicsEnvCfg",
                         "rl_games_sapg_nolstm_cfg_entry_point": str(CFG / "PoseReachSAPGNoLSTM.yaml")})

    @hydra_task_config_with_yaml(TASK, "rl_games_sapg_nolstm_cfg_entry_point")
    def run(env_cfg, agent_cfg) -> None:
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        env_cfg.sim.device = "cuda:0"; env_cfg.seed = a.seed
        env_cfg.log.design_dir = str(run_dir / "design_stats")
        env = gym.make(TASK, cfg=env_cfg); u = env.unwrapped; dev = u.device
        names = [s.name for s in u.hand_set.specs]
        id_of = {h["spec"]: h["id"] for h in man["hands"]}
        ids = [id_of.get(nm) or id_of.get(str(Path(nm).relative_to(REPO)) if Path(nm).is_absolute() else nm) for nm in names]
        assert None not in ids and len(ids) == E, (names[:3], list(id_of)[:3])
        hoe = u.hand_of_env.long()
        idx = torch.stack([torch.nonzero(hoe == e).flatten() for e in range(E)])        # [E, n] (equal counts or this fails)
        assert idx.shape == (E, a.envs_per_design), idx.shape
        obs, _ = env.reset()
        pol, crit = obs["policy"], obs["critic"]
        n_act = u.action_space.shape[-1]
        n_arm = n_act - u.joint_enabled.shape[1]
        mask = torch.ones(E, n_act, device=dev)
        mask[:, list(ARM_LOCKED)] = 0.0
        mask[:, n_arm:] = u.joint_enabled[idx[:, 0]]
        # every env of a design must share its ghost-slot pattern
        assert bool((u.joint_enabled[idx] == u.joint_enabled[idx[:, :1]]).all())
        cfg = PPOCfg(chunk=a.chunk)
        agent = EnsembleAgent(E, pol.shape[-1], crit.shape[-1], n_act, mask, cfg).to(dev)
        opt = EnsembleAdam(agent.parameters(), E)
        print(f"[evodex] {E} designs x {a.envs_per_design} envs; obs {pol.shape[-1]}, state {crit.shape[-1]}, actions {n_act} "
              f"(real per design: {mask.sum(1).int().tolist()}); {a.updates} updates x {a.horizon} steps", flush=True)
        wb = None
        if a.wandb_project:
            try:
                import wandb
                wb = wandb.init(project=a.wandb_project, name=a.wandb_name or run_dir.name, group=a.wandb_group or None,
                                dir=str(run_dir), config={"designs": ids, **vars(cfg), "envs_per_design": a.envs_per_design,
                                                          "updates": a.updates, "horizon": a.horizon})
            except Exception as e:                                            # noqa: BLE001
                print(f"[evodex] wandb off: {e}", flush=True)
        g = lambda x: x[idx]                                                 # noqa: E731  [N, ...] -> [E, n, ...]
        hist = {"update": [], "rew": [], "kl": [], "lr": [], "std": []}
        t0, steps = time.time(), 0
        for it in range(a.updates):
            R = {k: [] for k in ("obs", "state", "act", "mu", "logp", "val", "rew", "done", "trunc")}
            ls = agent.log_std.detach()[:, 0].clone()
            for t in range(a.horizon):
                o, s = g(pol), g(crit)
                act, lp, v, mu = agent.act(o, s)
                full = torch.zeros(u.num_envs, n_act, device=dev); full[idx] = act
                obs, rew, term, trunc, _ = env.step(full)
                pol, crit = obs["policy"], obs["critic"]
                for k, x in (("obs", o), ("state", s), ("act", act), ("mu", mu), ("logp", lp), ("val", v),
                             ("rew", g(rew.float())), ("done", g((term | trunc).float())), ("trunc", g(trunc.float()))):
                    R[k].append(x)
            steps += a.horizon * u.num_envs
            roll = {k: torch.stack(v) for k, v in R.items()}
            roll["last_val"] = agent.value(g(crit)); roll["log_std"] = ls
            st = agent.update(roll, opt)
            if it % a.log_every == 0 or it == a.updates - 1:
                r = roll["rew"].mean((0, 2))
                for k, x in (("rew", r), ("kl", st["kl"]), ("lr", st["lr"]), ("std", st["std"])):
                    hist[k].append([round(float(y), 6) for y in x])
                hist["update"].append(it)
                fps = steps / (time.time() - t0)
                print(f"[evodex] update {it}/{a.updates}: reward/step {float(r.mean()):.4f} (designs {float(r.min()):.4f}..{float(r.max()):.4f}), "
                      f"kl {float(st['kl'].mean()):.4f}, lr {float(st['lr'].min()):.1e}..{float(st['lr'].max()):.1e}, "
                      f"std {float(st['std'].mean()):.3f}, v_loss {float(st['v_loss'].mean()):.3f}, {fps:,.0f} env steps/s", flush=True)
                if wb is not None:
                    wb.log({"fps": fps, **{f"d{e}/{k}": float(hist[k][-1][e]) for e in range(E) for k in ("rew", "kl", "lr", "std")},
                            "mean/rew": float(r.mean()), "mean/kl": float(st["kl"].mean())}, step=it)
        # the env dumps per-episode rows every design_interval_steps; flush what's left so the last window is complete
        if getattr(u, "_dl", None) is not None and u._dl["rows"]:
            u._design_dump()
        pd = run_dir / "policies"; pd.mkdir(exist_ok=True)
        for e, i in enumerate(ids):
            torch.save({"id": i, "spec": man["hands"][e]["spec"] if man["hands"][e]["id"] == i else None, **agent.design_state(e)}, pd / f"{i}.pt")
        dt = time.time() - t0
        (run_dir / "train_summary.json").write_text(json.dumps({
            "designs": ids, "envs_per_design": a.envs_per_design, "updates": a.updates, "horizon": a.horizon,
            "env_steps": steps, "seconds": dt, "env_steps_per_s": steps / dt, "history": hist}, indent=1))
        print(f"[evodex] done: {steps:,} env steps in {dt / 60:.1f} min ({steps / dt:,.0f}/s); policies -> {pd}", flush=True)
        if wb is not None:
            wb.finish()
        env.close()

    run()
    app.close()


if __name__ == "__main__":
    main()
