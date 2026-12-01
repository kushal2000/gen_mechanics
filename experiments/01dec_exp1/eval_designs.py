"""Exp 1 (1 Dec 2026): evaluate designs in the exact v15 training env (XSectionOlympicsEnv: all-fingers rule on, finger
cross-section randomisation over each design's envs; env config replayed from the HoD training run), --envs envs per
design, each env's FIRST episode, SAMPLED actions. Policy: --transformer <policy.pth> (one shared HoD policy; its training
run's agent config) or --ensemble (EvoDex: each manifest row carries "policy", that design's own MLP .pt).
    python eval_designs.py --manifest M --train-run TR (--transformer P | --ensemble) --out O.json [--envs 100]
"""
import argparse, json, os, sys, tempfile, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path[:0] = [str(REPO), str(REPO / "experiments/14nov_analyze_v4"), str(REPO / "experiments/30nov_v15"),
                str(REPO / "experiments/28nov_all_fingers"), str(REPO / "experiments/01dec_evodex")]
for k, v in (("ALLF_ON", "1"), ("ALLF_DIST", "0.02"), ("ALLF_WINDOW", "1.0"), ("ALLF_GUIDE", "0")):
    os.environ[k] = v
import zero_shot_commercial as zs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--train-run", required=True)
ap.add_argument("--transformer"); ap.add_argument("--ensemble", action="store_true")
ap.add_argument("--envs", type=int, default=100); ap.add_argument("--seed", type=int, default=7400)
ap.add_argument("--out", required=True); ap.add_argument("--max-steps", type=int, default=30000)
args = ap.parse_args()
from isaaclab.app import AppLauncher  # noqa: E402
lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
la, _ = lp.parse_known_args([]); la.headless = True
app = AppLauncher(la).app

import torch, yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import isaacsimenvs  # noqa: E402,F401
from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg  # noqa: E402
from xsection_env import XSectionOlympicsEnv  # noqa: E402

man = json.loads(Path(args.manifest).read_text()); rows = man["hands"]; E = len(rows)
full = OmegaConf.to_container(OmegaConf.load(zs.hydra_cfg(args.train_run)), resolve=True)
env_d = full["env"]
for k in ("observation_space", "state_space", "action_space"):
    env_d.pop(k, None)
mpath = str(Path(args.manifest).resolve().relative_to(REPO))
ref = f"multi:template:{mpath}"
cfg = InHandOlympicsEnvCfg(); cfg.from_dict(env_d)
cfg.hand.robot_spec = ref; cfg.scene.num_envs = args.envs * E
cfg.reset.stagger_initial_episodes = False; cfg.reset.table_safe = True
cfg.log.group_stats = cfg.log.design_stats = False; cfg.seed = args.seed
t0 = time.time()
env = XSectionOlympicsEnv(cfg)
obs, _ = env.reset()
print(f"[eval] {E} designs x {args.envs} envs, built in {time.time() - t0:.0f} s", flush=True)
dev, n, n_act = env.device, env.num_envs, env.action_space.shape[-1]
hoe = env.hand_of_env.long()
names = [s.name for s in env.hand_set.specs]
def norm(s): return str(Path(s).resolve()) if Path(s).is_absolute() else str((REPO / s).resolve())
row_of = {norm(r["spec"]): r for r in rows}
order = [row_of[norm(nm)] for nm in names]                       # hand index -> manifest row
if args.ensemble:
    from ensemble_ppo import EnsembleAgent, PPOCfg
    idx = torch.stack([torch.nonzero(hoe == e).flatten() for e in range(E)])
    D = [torch.load(r["policy"]) for r in order]
    n_arm = n_act - env.joint_enabled.shape[1]
    mask = torch.stack([d["act_mask"] for d in D]).to(dev)
    envmask = mask.clone(); envmask[:, n_arm:] = env.joint_enabled[idx[:, 0]].float()
    assert torch.equal(mask, envmask), "design / policy action masks differ"
    ag = EnsembleAgent(E, obs["policy"].shape[-1], obs["critic"].shape[-1], n_act, mask, PPOCfg(hidden=tuple(D[0]["hidden"]))).to(dev)
    with torch.no_grad():
        for e, d in enumerate(D):
            for k in range(len(ag.actor.W)):
                ag.actor.W[k][e] = d["actor_W"][k].to(dev); ag.actor.b[k][e] = d["actor_b"][k].to(dev)
                ag.critic.W[k][e] = d["critic_W"][k].to(dev); ag.critic.b[k][e] = d["critic_b"][k].to(dev)
            ag.log_std[e] = d["log_std"].to(dev)
            ag.obs_rms.mean[e] = d["obs_mean"].to(dev); ag.obs_rms.var[e] = d["obs_var"].to(dev)
            ag.state_rms.mean[e] = d["state_mean"].to(dev); ag.state_rms.var[e] = d["state_var"].to(dev)
            ag.value_rms.mean[e] = d["value_mean"].to(dev); ag.value_rms.var[e] = d["value_var"].to(dev)
    def policy(o):
        a, *_ = ag.act(o["policy"][idx], o["critic"][idx], update_rms=False)
        full = torch.zeros(n, n_act, device=dev); full[idx] = a; return full
else:
    from coevolution.eval.rl_player import RlPlayer
    acfg = full["agent"]; acfg["params"]["config"]["multi_gpu"] = False; acfg["params"]["network"]["robot_spec"] = ref
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); yaml.safe_dump({"train": acfg}, f); f.close()
    player = RlPlayer(obs["policy"].shape[-1], n_act, f.name, args.transformer, device=dev, sapg_expl_coef=0.0, num_envs=n)
    def policy(o):
        return player.get_normalized_action(o["policy"], deterministic_actions=False)
obs, _ = env.reset()
goals = torch.full((n,), float("nan"), device=dev); steps = 0; t1 = time.time()
while bool(goals.isnan().any()) and steps < args.max_steps:
    with torch.no_grad():
        act = policy(obs)
    obs, _, term, trunc, extras = env.step(act); steps += 1
    done = (term | trunc) & goals.isnan()
    if bool(done.any()):
        goals = torch.where(done, extras["episode_final"]["successes"].float(), goals)
goals = torch.where(goals.isnan(), env.successes.float(), goals)
res = {}
for e, r in enumerate(order):
    g = goals[hoe == e].cpu()
    res[r["id"]] = {"goals_per_episode": float(g.mean()), "sem": float(g.std() / len(g) ** 0.5), "share_with_goal": float((g >= 1).float().mean()),
                    "envs": len(g), **{k: r[k] for k in ("cell", "pred", "label", "fitness", "gen") if k in r}}
    print(f"[eval] {r['id']}: {float(g.mean()):.3f} goals/ep", flush=True)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(res, indent=1))
print(f"[eval] {steps} steps in {time.time() - t1:.0f} s -> {args.out}", flush=True)
env.close(); app.close()
