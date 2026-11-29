"""How fast does the wrist move, and are first goals thrown or carried? (26 Nov 2026) The env as the co-evolution trains it
(the policy's own config, one hand, 64 envs, seed 7400, sampled actions), 900 steps. Per step: the wrist's linear speed
(x/y/z joint velocities), the pen's speed and height. Per goal: the pen's speed at the step it counts, the wrist's peak
speed over the 30 steps before. A first goal hit with the pen faster than 0.5 m/s is a throw (a held pen moves with the
wrist, <= its speed cap).

    .venv_isaacsim/bin/python experiments/26nov_v11/diag_wrist_speed.py --hand <spec> --policy v9/k5_margin:2 --out x.json
"""
import argparse, json, os, sys, traceback
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments/14nov_analyze_v4"))
ap = argparse.ArgumentParser(); ap.add_argument("--hand", required=True); ap.add_argument("--policy", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=900); a = ap.parse_args()
from isaaclab.app import AppLauncher
lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp); la, _ = lp.parse_known_args([]); la.headless = True
app = AppLauncher(la).app
res = {"hand": a.hand, "policy": a.policy}
try:
    import tempfile, torch, yaml, numpy as np
    from omegaconf import OmegaConf
    import isaacsimenvs, zero_shot_commercial as zs
    from coevolution.eval.rl_player import RlPlayer
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    zs.CAMPAIGN = REPO / "debug_outputs/coevolve/v9"
    p = zs.resolve(a.policy)
    full = OmegaConf.to_container(OmegaConf.load(Path(p["train_run"]) / ".hydra/config.yaml"), resolve=True)
    d = full["env"]
    for k in ("observation_space", "state_space", "action_space"): d.pop(k, None)
    ref = f"multi:finger:{zs.hand_ref(a.hand)}"
    cfg = InHandOlympicsEnvCfg(); cfg.from_dict(d); cfg.hand.robot_spec = ref; cfg.scene.num_envs = 64
    cfg.reset.stagger_initial_episodes = False; cfg.reset.table_safe = True; cfg.log.group_stats = cfg.log.design_stats = False; cfg.seed = 7400
    env = InHandOlympicsEnv(cfg); obs, _ = env.reset()
    ag = full["agent"]; ag["params"]["config"]["multi_gpu"] = False; ag["params"]["network"]["robot_spec"] = ref
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); yaml.safe_dump({"train": ag}, f); f.close()
    pl = RlPlayer(obs["policy"].shape[-1], env.action_space.shape[-1], f.name, p["policy"], device=env.device, sapg_expl_coef=0.0, num_envs=64)
    obs, _ = env.reset()
    w = env.wrist_ids[:3]; wspd, pspd, hist, goals = [], [], [], []
    prev = env.successes.clone()
    for t in range(a.steps):
        with torch.no_grad():
            act = pl.get_normalized_action(obs["policy"], deterministic_actions=False)
        obs, _, term, trunc, ex = env.step(act)
        ws = env.robot.data.joint_vel[:, w].norm(dim=-1); pv = env.pen.data.root_lin_vel_w.norm(dim=-1)
        wspd.append(ws.cpu().numpy()); pspd.append(pv.cpu().numpy()); hist.append(ws.cpu().numpy())
        hit = (env.successes > prev) & ~(term | trunc)
        if "episode_final" in ex:                       # a goal on the step an episode ends still counts
            hit |= (term | trunc) & (ex["episode_final"]["successes"].to(prev.device) > prev)
        for e in hit.nonzero().flatten().tolist():
            first = int(prev[e]) == 0
            goals.append({"first": first, "pen_speed": float(pv[e]), "wrist_peak_30": float(np.max([h[e] for h in hist[-30:]]))})
        prev = torch.where(term | trunc, torch.zeros_like(prev), env.successes.clone())
    W, P = np.concatenate(wspd), np.concatenate(pspd)
    res.update({"wrist_cap": float(cfg.action.wrist_max_speed_lin), "wrist_pct": {q: float(np.percentile(W, q)) for q in (50, 75, 90, 95, 99)},
                "wrist_share_at_cap": float(np.mean(W > 0.9 * cfg.action.wrist_max_speed_lin)), "pen_pct": {q: float(np.percentile(P, q)) for q in (50, 90, 99)},
                "goals": goals})
except Exception:
    res["error"] = traceback.format_exc()[-1500:]
Path(a.out).write_text(json.dumps(res)); os._exit(0)
