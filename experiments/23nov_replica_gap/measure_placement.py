"""Where the hand actually sits in the sim (24 Nov 2026): palm centre, fingertips and pen in the env frame right after
reset, with every joint (wrist included) then set to its default and the pen left where reset put it. 64 envs, seed 7400,
env config of v9/k5_margin as zero_shot_commercial.py builds it.

    .venv_isaacsim/bin/python experiments/23nov_replica_gap/measure_placement.py --hand <hand> --out x.json
"""
import argparse, json, os, sys, traceback
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments/14nov_analyze_v4"))
ap = argparse.ArgumentParser(); ap.add_argument("--hand", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--policy", default="v9/k5_margin:2"); a = ap.parse_args()
from isaaclab.app import AppLauncher
lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp); la, _ = lp.parse_known_args([]); la.headless = True
app = AppLauncher(la).app
res = {"hand": a.hand}
try:
    import torch
    from omegaconf import OmegaConf
    import isaacsimenvs, zero_shot_commercial as zs
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    from isaacsimenvs.common.obs_geometry import apply_local_offset
    p = zs.resolve(a.policy)
    d = OmegaConf.to_container(OmegaConf.load(Path(p["train_run"]) / ".hydra/config.yaml"), resolve=True)["env"]
    for k in ("observation_space", "state_space", "action_space"): d.pop(k, None)
    cfg = InHandOlympicsEnvCfg(); cfg.from_dict(d)
    cfg.hand.robot_spec = f"multi:finger:{zs.hand_ref(a.hand)}"; cfg.scene.num_envs = 64
    cfg.reset.stagger_initial_episodes = False; cfg.reset.table_safe = True
    cfg.log.group_stats = cfg.log.design_stats = False; cfg.seed = 7400
    env = InHandOlympicsEnv(cfg); env.reset()
    def state():
        o = env.scene.env_origins; b = env.robot.data.body_state_w[:, env.palm_body]
        c = apply_local_offset(b[:, :3], b[:, 3:7], env.palm_center_offset, (env.num_envs,)) - o
        t = env.fingertips() - o.unsqueeze(1); pen = env.pen_pose()[0]; pen = pen - o if float(pen[-1].norm()) > 3 else pen
        n = env.hand_set.specs[0].num_fingertips if env.hand_set is not None else t.shape[1]
        f = lambda x: [round(float(v) * 1000, 1) for v in x.mean(0)]
        return {"root_mm": f(b[:, :3] - o), "palm_centre_mm": f(c), "pen_mm": f(pen),
                "centre_minus_pen_mm": f(c - pen), "tips_mm": [[round(float(v) * 1000) for v in t[:, i].mean(0)] for i in range(n)],
                "tip_z_min_mm": round(float(t[:, :n, 2].min(1).values.mean()) * 1000, 1)}
    res["reset"] = state()
    q = env.robot.data.default_joint_pos.clone()
    env.robot.write_joint_state_to_sim(q, torch.zeros_like(q)); env.robot.set_joint_position_target(q)
    env.sim.forward(); env.robot.update(0.0); res["home"] = state()
    res["table_top_mm"] = cfg.table.top_height * 1000
except Exception:
    res["error"] = traceback.format_exc()[-1500:]
Path(a.out).write_text(json.dumps(res, indent=1)); os._exit(0)
