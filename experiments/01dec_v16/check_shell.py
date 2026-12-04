"""v16 shell check (1 Dec 2026): 8 v14 designs x 6 copies in ShellOlympicsEnv. Reads back design 0's copies (box scale /
translate, capsule radius / translate), then zero actions (anything interpenetrating at rest shows as joint-velocity
spikes) and random actions (physics finite, pen sane). Compared with v15's XSectionOlympicsEnv on the same designs."""
import argparse, json, os, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(Path(__file__).parent), str(REPO / "experiments/30nov_v15"), str(REPO / "experiments/28nov_all_fingers")]
from isaaclab.app import AppLauncher
lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp); a, _ = lp.parse_known_args([]); a.headless = True
app = AppLauncher(a).app
out = {}
try:
    import torch
    os.environ["ALLF_ON"] = "0"
    which = os.environ.get("WHICH", "shell")
    if which == "shell":
        from shell_env import ShellOlympicsEnv as Env
    else:
        from xsection_env import XSectionOlympicsEnv as Env
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    import omni.usd
    from pxr import Usd
    m = json.load(open(REPO / "debug_outputs/coevolve/v14/k5_allf/gen_0010/manifest.json"))
    man = Path(tempfile.mkdtemp()) / "manifest.json"
    man.write_text(json.dumps({"generation": 0, "grid": m["grid"], "hands": m["hands"][:8]}))
    cfg = InHandOlympicsEnvCfg(); cfg.hand.robot_spec = f"multi:template:{man}"; cfg.scene.num_envs = 48; cfg.task.names = ["pen_repose"]
    env = Env(cfg)
    stage = omni.usd.get_context().get_stage()
    h0 = [e for e in range(48) if int(env.hand_of_env[e]) == 0]
    for e in h0:
        root = f"/World/envs/env_{e}/Robot"; sc, tr, rad = [], [], []
        for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if p.GetTypeName() == "Cube":
                w = p.GetParent(); s_ = w.GetAttribute("xformOp:scale").Get(); t_ = w.GetAttribute("xformOp:translate").Get()
                sc.append(tuple(round(v * 1000, 1) for v in s_[1:])); tr.append(tuple(round(v * 1000, 1) for v in (t_ or (0, 0, 0))))
            if p.GetTypeName() == "Capsule":
                rad.append(round(p.GetAttribute("radius").Get() * 1000, 1))
                ct = p.GetAttribute("xformOp:translate").Get(); order = p.GetAttribute("xformOpOrder").Get()
                ctr = (tuple(round(v * 1000, 1) for v in ct) if ct is not None else None, list(order or []))
        print(f"  env {e}: box (w, d) {sorted(set(sc))} mm; first box translate {tr[:1]} mm; tip radii {sorted(set(rad))}; last tip translate/ops {ctr}", flush=True)
    obs, _ = env.reset()
    jv = 0.0
    for t in range(60):
        obs, *_ = env.step(torch.zeros(48, env.action_space.shape[-1], device=env.device))
        jv = max(jv, float(env.robot.data.joint_vel.abs().max()))
    bad = 0
    for t in range(300):
        act = (torch.rand(48, env.action_space.shape[-1], device=env.device) * 2 - 1) * 0.5
        obs, rew, term, trunc, _ = env.step(act)
        bad += int((~torch.isfinite(obs["policy"])).any())
    pos, _ = env.pen_pose()
    out = {"which": which, "max_joint_vel_zero_action": jv, "nonfinite_steps": bad,
           "pen_z": [float(pos[:, 2].min()), float(pos[:, 2].max())], "max_abs_q": float(env.robot.data.joint_pos.abs().max())}
    print("RESULT", json.dumps(out), flush=True)
except Exception:
    import traceback; traceback.print_exc()
Path(REPO / f"experiments/01dec_v16/check_{os.environ.get('WHICH', 'shell')}.json").write_text(json.dumps(out))
os._exit(0)
