"""Film pen_insert episodes on ONE v16 design (17 Dec 2026): the template scene (as trained), the plain env (all-fingers
gate off), a translucent green goal pen, the socket in slate blue, a camera following the palm-pen midpoint.
  --mode policy    the v16 gen-<gen> policy (sampled actions; --deterministic for the mean), --episodes episodes
  --mode drop      no policy: the hand moved up and away, the pen teleported onto goal A (upright over the hole,
                   aligned, or --roll-deg off), then left to fall -- what the physics does with an aligned pen
    .venv_isaacsim/bin/python experiments/17dec_pen_insertion/render_insert.py --design <id> [--mode policy] [--episodes 2]
Writes debug_outputs/17dec_pen_insertion/videos/<mode>/<design>/ep<NN>_<goals>goals.mp4 and summary.json."""
from __future__ import annotations

import argparse, json, math, os, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
REASONS = ("max_successes", "timeout", "dropped", "fell", "away", "off_course")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True); ap.add_argument("--gen", type=int, default=49)
    ap.add_argument("--mode", choices=("policy", "drop"), default="policy")
    ap.add_argument("--episodes", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--roll-deg", type=float, default=0.0); ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--onehot", choices=("native", "repose"), default="native")
    ap.add_argument("--physx", choices=("default", "p2p"), default="default")
    ap.add_argument("--fps", type=int, default=30); ap.add_argument("--res", default="640,480")
    ap.add_argument("--eye", default="0.28,-0.28,0.16"); ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--peg", choices=("none", "round"), default="none")
    ap.add_argument("--clearance", type=float, default=None, help="mm per side (default PenInsertCfg's)")
    ap.add_argument("--pre-insert-tol", type=float, default=None, help="mm (default: the env's first-goal tolerance)")
    ap.add_argument("--policy", default=None, help="a policy.pth to play instead of v16 gen-<gen>'s (e.g. a fine-tune)")
    ap.add_argument("--manifest", default=None, help="the manifest holding --design (default: the v16 design set)")
    ap.add_argument("--tag", default="", help="prefix for the output folder name (e.g. ft_g2)")
    a = ap.parse_args()
    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([]); la.headless, la.enable_cameras = True, True
    app = AppLauncher(la).app  # noqa: F841
    try:
        run(a)
    except Exception:
        import traceback; traceback.print_exc()
    os._exit(0)


def run(a) -> None:
    import imageio, numpy as np, torch
    from PIL import Image, ImageDraw, ImageFont
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul
    import common as C
    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from smoke_insert import P2P_PHYSX
    man = json.loads((Path(a.manifest) if a.manifest else C.DESIGNS).read_text())
    h = next(x for x in man["hands"] if x["id"] == a.design)
    out = C.OUT / "videos" / ((a.tag + "_" if a.tag else "") + a.mode + (f"_roll{a.roll_deg:g}" if a.mode == "drop" and a.roll_deg else "")
                              + ("_mean" if a.deterministic else "") + ("_onehotrepose" if a.onehot == "repose" else "")
                              + (f"_round_c{a.clearance if a.clearance is not None else 0.5:g}" if a.peg == "round" else "")
                              + (f"_t{a.pre_insert_tol:g}" if a.pre_insert_tol is not None else "")) / a.design
    out.mkdir(parents=True, exist_ok=True)
    one = out / "manifest.json"
    one.write_text(json.dumps({"generation": man["generation"], "grid": man["grid"], "hands": [h]}))
    ref = f"multi:template:{one}"
    W, H = (int(v) for v in a.res.split(","))
    EYE = np.array([float(v) for v in a.eye.split(",")])
    cfg, full = C.make_cfg(a.gen, ref, 1, "pen_insert", seed=a.seed)
    cfg.viewer.resolution = (W, H)
    cfg.pen_insert.peg = a.peg
    if a.clearance is not None:
        cfg.pen_insert.clearance = a.clearance / 1000
    if a.pre_insert_tol is not None:
        cfg.pen_insert.pre_insert_tolerance = a.pre_insert_tol / 1000
    if a.physx == "p2p":
        for k, v in P2P_PHYSX.items():
            setattr(cfg.sim.physx, k, v)
    env = InHandOlympicsEnv(cfg, render_mode="rgb_array")
    if a.onehot == "repose":
        C.alias_onehot(env, "pen_repose")
    pen = cfg.pen
    goal_vis = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/goal_pen", markers={
        "pen": sim_utils.CuboidCfg(size=(pen.length, pen.diameter, pen.diameter),
                                   visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.2), opacity=0.35))}))
    try:
        pm = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.90, 0.30, 0.15), roughness=0.4)
        pm.func("/World/Looks/render_pen", pm)
        sim_utils.bind_visual_material("/World/envs/env_0/Pen", "/World/Looks/render_pen")
    except Exception as exc:
        print(f"[render] pen colour not applied: {exc}", flush=True)
    obs, _ = env.reset()
    player = None
    if a.mode == "policy":
        player = C.make_player(full, ref, a.policy or str(C.RUN / f"gen_{a.gen:04d}/policy.pth"), obs["policy"].shape[-1],
                               env.action_space.shape[-1], env.device, 1)
    torch.manual_seed(a.seed)
    try:
        big, small = ImageFont.truetype("DejaVuSans-Bold.ttf", 18), ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        big = small = ImageFont.load_default()
    task, dev = env.tasks[0], env.device
    origins = env.scene.env_origins
    stride = max(1, int(round(1.0 / (a.fps * float(env.step_dt)))))
    label = f"v16 design {a.design} ({h['niche']}, {h['cell']})"
    sub = (f"v16 gen {a.gen} policy, zero-shot{' (mean action)' if a.deterministic else ''}" if a.mode == "policy"
           else f"scripted drop: pen placed on goal A, roll error {a.roll_deg:g} deg")
    cam = None
    for _ in range(4):
        env.render()

    def frame(ep):
        nonlocal cam
        goal_vis.visualize(env.goal_pos + origins, env.goal_quat)
        mid = 0.5 * (env.robot.data.body_pos_w[0, env.palm_body] + env.pen.data.root_pos_w[0]).cpu().numpy()
        if a.mode == "drop":
            mid = (task.socket_pos[0] + origins[0]).cpu().numpy() + np.array([0, 0, 0.06])
        cam = mid if cam is None else 0.92 * cam + 0.08 * mid
        env.sim.set_camera_view(eye=(cam + EYE).tolist(), target=cam.tolist())
        im = Image.fromarray(np.asarray(env.render())[..., :3]); d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W, 50], fill=(20, 20, 20))
        ph = "pre-insert (A)" if int(task.phase[0]) == 0 else "insert (B)"
        d.text((8, 4), f"pen insertion, 0.5 mm slot   episode {ep}   goals {int(env.successes[0])}   goal: {ph}",
               font=big, fill=(255, 255, 255))
        d.text((8, 28), f"{label} | {sub}", font=small, fill=(205, 205, 205))
        return np.asarray(im)

    eps = []
    for ep in range(1, a.episodes + 1):
        frames = []
        if a.mode == "drop":
            q = env.robot.data.joint_pos.clone()
            w = env.wrist_ids
            q[:, w[0]] = -0.10; q[:, w[1]] = -float(torch.sign(task.socket_pos[0, 1])) * 0.10; q[:, w[2]] = 0.20
            for s in range(150):
                obs, *_ = env.step(env.action_toward(q))
                q[:, env.hand_ids] = env.robot.data.joint_pos[:, env.hand_ids]
                if s % stride == 0:
                    frames.append(frame(ep))
            ids = torch.zeros(1, dtype=torch.long, device=dev)
            task.phase[:] = 0; task._goal(ids)
            env.successes[:] = 0; env.near_goal_steps[:] = 0; env.episode_length_buf[:] = 0
            axis = quat_apply(env.goal_quat, torch.tensor([[1.0, 0, 0]], device=dev))
            env.place_pen(ids, env.goal_pos.clone(),
                          quat_mul(quat_from_angle_axis(torch.tensor([math.radians(a.roll_deg)], device=dev), axis),
                                   env.goal_quat.clone()))
        g, why = 0, "running"
        for s in range(a.max_steps):
            if a.mode == "policy":
                with torch.no_grad():
                    act = player.get_normalized_action(obs["policy"], deterministic_actions=a.deterministic)
            else:
                act = env.action_toward(q)
                q[:, env.hand_ids] = env.robot.data.joint_pos[:, env.hand_ids]
            obs, _, term, trunc, ex = env.step(act)
            if s % stride == 0 and not bool((term | trunc)[0]):    # a done step's scene is already the next episode's
                frames.append(frame(ep))
            if bool((term | trunc)[0]):
                fin = ex["episode_final"]
                g = int(float(fin["successes"][0])); why = next((r for r in REASONS if bool(fin[f"done_{r}"][0])), "?")
                break
            if a.mode == "drop" and s > 240:
                g, why = int(env.successes[0]), "drop window over"
                break
        for _ in range(15):                                  # hold the last frame half a second
            frames.append(frames[-1])
        name = f"ep{ep:02d}_{g}goals_{why}.mp4"
        imageio.mimwrite(out / name, frames, fps=a.fps, quality=8, macro_block_size=None)
        eps.append({"episode": ep, "goals": g, "ended": why, "clip": name})
        print(f"[render] {a.design} {a.mode} episode {ep}: {g} goals, {why} -> {out / name}", flush=True)
        if a.mode == "drop":
            obs, _ = env.reset()
    (out / "summary.json").write_text(json.dumps({"design": a.design, "mode": a.mode, "episodes": eps}, indent=1))


if __name__ == "__main__":
    main()
