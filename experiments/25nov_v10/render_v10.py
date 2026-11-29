"""Film a co-evolution run's policy in Isaac Sim (27 Nov 2026): one clip per hand plus a grid, the run's own training env
config, its gen-G policy (sampled actions, as every evaluation), a camera following the palm-pen midpoint, a translucent
green pen at the goal pose (render-only marker, no physics) and a live goal counter.

Hands: the --top best trained designs of that generation from different finger counts (labels.json), --replicas
(commercial_snapped names) and --seeds (gen-0 seed ids from the transfer monitor's list), in one template scene.

    GENMECH_KEEP_VISUALS=1 .venv_isaacsim/bin/python experiments/25nov_v10/render_v10.py --run debug_outputs/coevolve/v10/k5_lp \
        --gen 12 [--top 4] [--replicas wuji2 leap] [--seeds 2] [--seconds 15]
Writes debug_outputs/coevolve/<campaign>/videos/<run>_gen<G>/<hand>.mp4 and grid.mp4.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def pick(run: Path, gen: int, top: int, replicas: list[str], n_seeds: int, campaign: str) -> list[dict]:
    reg = json.loads((run / "designs.json").read_text())
    lab = json.loads((run / f"gen_{gen:04d}/labels.json").read_text())
    out, seen_f = [], set()
    for i in sorted(lab, key=lambda i: -lab[i][0]):            # best designs, one per finger count
        f = reg[i]["niche"].split("_")[0]
        if f in seen_f or not reg[i].get("spec"):
            continue
        seen_f.add(f)
        out.append({"id": i, "spec": reg[i]["spec"], "label": f"own design {i}", "sub": f"{reg[i]['niche']}  (label {lab[i][0]:.2f} goals/ep)"})
        if len(out) == top:
            break
    cd = REPO / "debug_outputs/coevolve" / campaign
    for r in replicas:
        sp = next((cd / "commercial_snapped").glob(f"{r}_*/*.spec.json"))
        out.append({"id": sp.parent.name, "spec": str(sp.relative_to(REPO)), "label": f"{r} replica (zero-shot)", "sub": "commercial hand rebuilt in the grammar"})
    if n_seeds:
        sys.path.insert(0, str(Path(__file__).parent))      # this campaign's transfer_monitor.py
        import transfer_monitor as tm
        for sp in tm.hand_sets(campaign)["seed"][:n_seeds]:
            p = Path(sp) if Path(sp).is_absolute() else REPO / sp
            out.append({"id": p.parent.name, "spec": str(p.relative_to(REPO)), "label": f"seed {p.parent.name} (zero-shot)", "sub": "gen-0 random design"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--gen", type=int, required=True)
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--replicas", nargs="*", default=["wuji2", "leap"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--res", default="640,480")
    ap.add_argument("--eye", default="0.30,-0.30,0.14", help="camera offset from the palm-pen midpoint (world, m)")
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()
    os.environ.setdefault("GENMECH_KEEP_VISUALS", "1")
    sys.path.insert(0, str(REPO))
    run = (REPO / args.run).resolve()
    campaign = run.parent.name
    S = json.loads((run / "state.json").read_text())
    train_run = Path(S["train_runs"][str(args.gen)])
    train_run = train_run if train_run.is_absolute() else REPO / train_run
    policy = run / f"gen_{args.gen:04d}/policy.pth"
    chosen = pick(run, args.gen, args.top, args.replicas, args.seeds, campaign)
    out = REPO / "debug_outputs/coevolve" / campaign / "videos" / f"{run.name}_gen{args.gen:04d}"
    out.mkdir(parents=True, exist_ok=True)
    grid = json.loads((run / f"gen_{args.gen:04d}/manifest.json").read_text())["grid"]
    man_path = out / "manifest.json"
    man_path.write_text(json.dumps({"generation": args.gen, "grid": grid, "hands": [{"id": c["id"], "spec": c["spec"]} for c in chosen]}, indent=1))

    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    a, _ = lp.parse_known_args([])
    a.headless, a.enable_cameras = True, True
    app = AppLauncher(a).app  # noqa: F841

    import imageio
    import numpy as np
    import torch
    import yaml
    from omegaconf import OmegaConf
    from PIL import Image, ImageDraw, ImageFont
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    import isaacsimenvs  # noqa: F401
    from coevolution.eval.rl_player import RlPlayer
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg

    W, H = (int(v) for v in args.res.split(","))
    EYE = np.array([float(v) for v in args.eye.split(",")])
    hydra = next(train_run.rglob(".hydra/config.yaml"))
    full = OmegaConf.to_container(OmegaConf.load(hydra), resolve=True)
    env_d = full["env"]
    for k in ("observation_space", "state_space", "action_space"):
        env_d.pop(k, None)
    ref = f"multi:template:{man_path}"
    cfg = InHandOlympicsEnvCfg()
    cfg.from_dict(env_d)
    cfg.hand.robot_spec = ref
    cfg.scene.num_envs = len(chosen)
    cfg.reset.stagger_initial_episodes = False
    cfg.log.group_stats = cfg.log.design_stats = False
    cfg.goal.max_successes = 200
    cfg.seed = 0
    cfg.viewer.resolution = (W, H)
    env = InHandOlympicsEnv(cfg, render_mode="rgb_array")
    pen = cfg.pen
    goal_vis = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/goal_pen", markers={
        "pen": sim_utils.CuboidCfg(size=(pen.length, pen.diameter, pen.diameter),
                                   visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.2), opacity=0.35))}))
    obs, _ = env.reset()
    acfg = full["agent"]
    acfg["params"]["config"]["multi_gpu"] = False
    acfg["params"]["network"]["robot_spec"] = ref
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({"train": acfg}, f)
    player = RlPlayer(obs["policy"].shape[-1], env.action_space.shape[-1], f.name, str(policy),
                      device=env.device, sapg_expl_coef=0.0, num_envs=env.num_envs)
    hand_of_env = env.hand_of_env.long().tolist()
    try:
        big, small = ImageFont.truetype("DejaVuSans-Bold.ttf", 20), ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        big = small = ImageFont.load_default()

    def caption(frame, title, sub):
        im = Image.fromarray(np.asarray(frame)[..., :3])
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W, 54], fill=(20, 20, 20))
        d.text((10, 4), title, font=big, fill=(255, 255, 255))
        d.text((10, 31), sub, font=small, fill=(205, 205, 205))
        return np.asarray(im)

    origins = env.scene.env_origins

    def goal_world():
        gp = env.goal_pos.clone()
        pw = env.pen.data.root_pos_w
        pp, _ = env.pen_pose()
        if float((pp - pw).norm(dim=-1).max()) > 0.5:        # pen_pose / goals in the env frame
            gp = gp + origins
        return gp

    steps = int(round(args.seconds / float(env.step_dt)))
    stride = max(1, int(round(1.0 / (args.fps * float(env.step_dt)))))
    clips = []
    tag = f"{campaign} {run.name} gen {args.gen}"
    for h, c in enumerate(chosen):
        e = hand_of_env.index(h)
        obs, _ = env.reset()
        for _ in range(4):
            env.render()
        frames, t0 = [], time.time()
        for t in range(steps):
            with torch.no_grad():
                act = player.get_normalized_action(obs["policy"], deterministic_actions=False)
            obs, *_ = env.step(act)
            if t % stride == 0:
                goal_vis.visualize(goal_world(), env.goal_quat)
                mid = 0.5 * (env.robot.data.body_pos_w[e, env.palm_body] + env.pen.data.root_pos_w[e]).cpu().numpy()
                env.sim.set_camera_view(eye=(mid + EYE).tolist(), target=mid.tolist())
                frames.append(caption(env.render(), f"{c['label']}   goals: {int(env.successes[e].item())}",
                                      f"{tag} policy | {c['sub']}"))
        clips.append(frames)
        imageio.mimwrite(out / f"{c['id']}.mp4", frames, fps=args.fps, quality=8, macro_block_size=None)
        print(f"[render] {c['id']}: {int(env.successes[e].item())} goals at the end, {time.time() - t0:.0f} s wall", flush=True)
    n = min(len(c) for c in clips)

    def tile(ts):
        rows = [np.concatenate(ts[i:i + args.cols], axis=1) for i in range(0, len(ts), args.cols)]
        if len(rows) > 1 and rows[-1].shape != rows[0].shape:
            pad = np.zeros((rows[0].shape[0], rows[0].shape[1] - rows[-1].shape[1], 3), dtype=rows[0].dtype)
            rows[-1] = np.concatenate([rows[-1], pad], axis=1)
        return np.concatenate(rows, axis=0)
    imageio.mimwrite(out / "grid.mp4", [tile([c[i] for c in clips]) for i in range(n)], fps=args.fps, quality=7,
                     macro_block_size=None)
    imageio.imwrite(out / "grid_last_frame.png", tile([c[-1] for c in clips]))
    print(f"[render] wrote {out}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
