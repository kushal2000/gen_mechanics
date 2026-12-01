"""Check v13's history fields hold what they claim (29 Nov 2026): one grammar hand, 64 envs, random actions."""
import argparse, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(Path(__file__).parent)]
from isaaclab.app import AppLauncher
lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp); a, _ = lp.parse_known_args([]); a.headless = True
app = AppLauncher(a).app
try:
    import torch, json
    os.environ["ALLF_ON"] = "0"
    import memory_env as M
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    man = json.load(open(REPO / "debug_outputs/coevolve/v12/k5_allf/gen_0000/manifest.json"))
    spec = man["hands"][0]["spec"]
    cfg = InHandOlympicsEnvCfg(); cfg.hand.robot_spec = f"multi:finger:{spec}"; cfg.scene.num_envs = 64; cfg.task.names = ["pen_repose"]
    base = list(cfg.obs.obs_list); cfg.obs.obs_list = tuple(base + list(M.HIST_FIELDS)); cfg.obs.state_list = tuple(list(cfg.obs.state_list) + list(M.HIST_FIELDS))
    env = M.MemoryAllFingersEnv(cfg)
    obs, _ = env.reset()
    sizes = M._envmod.field_sizes(cfg.action_space, env.joint_enabled.shape[1], env.tip_valid.shape[1], 8)
    off, c = {}, 0
    for f in cfg.obs.obs_list: off[f] = (c, c + sizes[f]); c += sizes[f]
    print("obs width", obs["policy"].shape[1], "expected", c)
    nh = env.joint_enabled.shape[1]; n_arm = cfg.action_space - nh
    def get(o, f): return o["policy"][:, off[f][0]:off[f][1]]
    hist = get(obs, "joint_pos_hist").view(64, nh, M.H); cur = get(obs, "joint_pos")[:, n_arm:]
    print("after reset: history == current:", torch.allclose(hist, cur.unsqueeze(-1).expand(-1, -1, M.H), atol=1e-5))
    past, alive = [], torch.ones(64, dtype=torch.bool, device=env.device)
    for t in range(20):
        act = (torch.rand(64, cfg.action_space, device=env.device) * 2 - 1) * 0.3
        obs, _, term, trunc, _ = env.step(act); alive &= ~(term | trunc); past.append(get(obs, "joint_pos")[:, n_arm:].clone())
    hist = get(obs, "joint_pos_hist").view(64, nh, M.H)[alive]
    P = [x[alive] for x in past]
    ok = [torch.allclose(hist[:, :, M.H - k], P[-1 - k * M.S], atol=1e-5) for k in range(1, M.H + 1)]
    print(f"envs without a reset: {int(alive.sum())}/64; history entry k (newest first) == joint_pos k*S steps ago: {ok}",
          "| newest differs from current:", bool((hist[:, :, -1] - P[-1]).abs().max() > 1e-4))
    kp = get(obs, "keypoints_rel_ee_hist").view(64, M.H, 12)
    print("pen history shape", tuple(kp.shape), "finite", bool(torch.isfinite(kp).all()))
except Exception:
    import traceback; traceback.print_exc()
os._exit(0)
