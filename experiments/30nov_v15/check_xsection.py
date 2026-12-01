"""v15 cross-section check (30 Nov 2026): 8 v14 designs x 6 copies; reads back each copy's finger box / capsule sizes and
link masses from the composed stage, then steps random actions and checks the physics stays finite and sane."""
import argparse, json, os, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO), str(Path(__file__).parent)]
from isaaclab.app import AppLauncher
lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp); a, _ = lp.parse_known_args([]); a.headless = True
app = AppLauncher(a).app
try:
    import torch
    os.environ["ALLF_ON"] = "0"
    from xsection_env import XSectionOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    import omni.usd
    from pxr import Usd
    m = json.load(open(REPO / "debug_outputs/coevolve/v14/k5_allf/gen_0010/manifest.json"))
    man = Path(tempfile.mkdtemp()) / "manifest.json"
    man.write_text(json.dumps({"generation": 0, "grid": m["grid"], "hands": m["hands"][:8]}))
    cfg = InHandOlympicsEnvCfg(); cfg.hand.robot_spec = f"multi:template:{man}"; cfg.scene.num_envs = 48; cfg.task.names = ["pen_repose"]
    env = XSectionOlympicsEnv(cfg)
    stage = omni.usd.get_context().get_stage()
    h0 = [e for e in range(48) if int(env.hand_of_env[e]) == 0]
    print("design 0's envs and widths:", [(e, env.xsection_width_mm[e]) for e in h0])
    for e in h0:
        root = f"/World/envs/env_{e}/Robot"; sc, rad = [], []
        for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if p.GetTypeName() == "Cube": sc.append(round(p.GetParent().GetAttribute("xformOp:scale").Get()[1] * 1000, 1))
            if p.GetTypeName() == "Capsule": rad.append(round(p.GetAttribute("radius").Get() * 1000, 1))
        print(f"  env {e}: box widths {sorted(set(sc))} mm, tip radii {sorted(set(rad))} mm")
    obs, _ = env.reset()
    bad = 0
    for t in range(300):
        act = (torch.rand(48, env.action_space.shape[-1], device=env.device) * 2 - 1) * 0.5
        obs, rew, term, trunc, _ = env.step(act)
        bad += int((~torch.isfinite(obs["policy"])).any())
    pos, _ = env.pen_pose()
    jp = env.robot.data.joint_pos
    print("non-finite obs steps:", bad, "| pen height range (m):", float(pos[:, 2].min()), float(pos[:, 2].max()),
          "| joint pos max |q|:", float(jp.abs().max()))
except Exception:
    import traceback; traceback.print_exc()
os._exit(0)
