"""Shadow repair copy (4 Dec 2026) of obs_ood/collect_obs.py: --policy and --hands (spec paths) as arguments, no grammar
hands by default; same recording. Run via run_slot.sh (the shared 3-slot GPU queue).
ORIGINAL DOC: What numbers does the policy see? (3 Dec 2026, the user: "Think in the POV of numbers the policy sees and how it
differs from the grammar versions"). One Isaac scene with N grammar hands drawn from v16/evo_shell_motor gen 18's
training manifest + the 8 calibrated vendor hands (gk set), the v16 gen 18 policy. Records the policy observation
vector (a) right after a reset with fingers at q = 0 (static: kinematic tokens), (b) every --every steps of a sampled
rollout with the training reset distribution (dynamic). -> debug_outputs/recentre_03dec/obs_ood/obs.npz
    .venv_isaacsim/bin/python experiments/03dec_recentre/obs_ood/collect_obs.py [--n-grammar 48] [--envs 16]"""
from __future__ import annotations
import argparse, json, os, random, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO / "experiments/14nov_analyze_v4")]
import zero_shot_commercial as zs  # noqa: E402
VENDOR = ["wuji2", "allegro", "leap", "xhand", "tesollo", "dex3", "shadow", "sharpa"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-grammar", type=int, default=0); ap.add_argument("--policy", default="v16/evo_shell_motor:18"); ap.add_argument("--hands", nargs="+", required=True); ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=400); ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--vendor-set", default="gk"); ap.add_argument("--out", default="debug_outputs/recentre_03dec/obs_ood/obs.npz")
    args = ap.parse_args()
    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp); la, _ = lp.parse_known_args([]); la.headless = True
    app = AppLauncher(la).app  # noqa: F841
    try:
        run(args)
    except Exception:
        import traceback; traceback.print_exc()
    os._exit(0)

def run(args):
    import numpy as np, torch, yaml
    from omegaconf import OmegaConf
    import isaacsimenvs  # noqa: F401
    from coevolution.eval.rl_player import RlPlayer
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    from isaacsimenvs.inhand_olympics.observations import field_sizes
    p = zs.resolve(args.policy)
    full = OmegaConf.to_container(OmegaConf.load(zs.hydra_cfg(p["train_run"])), resolve=True); env_d = full["env"]
    for k in ("observation_space", "state_space", "action_space"): env_d.pop(k, None)
    gram = []; vend = list(args.hands)
    hands = gram + vend
    cfg = InHandOlympicsEnvCfg(); cfg.from_dict(env_d)
    cfg.hand.robot_spec = "multi:finger:" + "+".join(zs.hand_ref(h) for h in hands); cfg.scene.num_envs = args.envs * len(hands)
    cfg.reset.stagger_initial_episodes = False; cfg.reset.table_safe = True
    cfg.log.group_stats = cfg.log.design_stats = False; cfg.seed = 7400
    env = InHandOlympicsEnv(cfg); hand_of = env.hand_of_env.long().cpu().numpy()
    n_hand = env.joint_enabled.shape[1]; n_tips = env.fingertips().shape[1]
    from isaacsimenvs.inhand_olympics import env as E
    sizes = field_sizes(env.cfg.action_space, n_hand, n_tips, E.NUM_TASK_SLOTS)
    frac, vel = env.cfg.reset.finger_pos_fraction, env.cfg.reset.finger_vel
    env.cfg.reset.finger_pos_fraction = 0.0; env.cfg.reset.finger_vel = 0.0
    obs, _ = env.reset(); static = obs["policy"].cpu().numpy().astype(np.float32)
    assert static.shape[1] == sum(sizes[f] for f in env.cfg.obs.obs_list), (static.shape, sizes)
    env.cfg.reset.finger_pos_fraction, env.cfg.reset.finger_vel = frac, vel
    acfg = OmegaConf.to_container(OmegaConf.load(zs.hydra_cfg(p["train_run"])), resolve=True)["agent"]
    acfg["params"]["config"]["multi_gpu"] = False; acfg["params"]["network"]["robot_spec"] = cfg.hand.robot_spec
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); yaml.safe_dump({"train": acfg}, f); f.close()
    player = RlPlayer(obs["policy"].shape[-1], env.action_space.shape[-1], f.name, p["policy"], device=env.device, sapg_expl_coef=0.0, num_envs=env.num_envs)
    obs, _ = env.reset(); dyn, act_log = [], []
    for t in range(args.steps):
        with torch.no_grad():
            a = player.get_normalized_action(obs["policy"], deterministic_actions=False)
        if t % args.every == 0:
            dyn.append(obs["policy"].cpu().numpy().astype(np.float16)); act_log.append(a.cpu().numpy().astype(np.float16))
        obs, *_ = env.step(a)
    np.savez_compressed(REPO / args.out, static=static, dyn=np.stack(dyn), act=np.stack(act_log), hand_of=hand_of,
                        hands=np.array(hands), n_grammar=args.n_grammar, obs_list=np.array(env.cfg.obs.obs_list),
                        sizes=json.dumps(sizes), joint_enabled=env.joint_enabled.cpu().numpy())
    print("[obs-ood] ->", args.out, static.shape, np.stack(dyn).shape, flush=True)

if __name__ == "__main__":
    main()
