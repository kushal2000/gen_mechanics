"""Film whole episodes of a co-evolution policy on ONE hand (30 Nov 2026) -- a grammar design / replica (template scene)
or a vendor hand (its registered name, e.g. dex3_left_uniform_handonly) -- with the run's training env config, the
all-fingers gate off (as every transfer eval), sampled actions, a camera following the palm-pen midpoint, a
translucent green goal pen and a caption with the episode number and its goals.

Every episode is filmed back to back; each episode with at least one goal is saved as its own clip, plus the first
goal-less episode as a typical failure, until --want successful episodes or --max-episodes. summary.json lists every
episode's goals and how it ended, so the clips are never read without their base rate.

    GENMECH_KEEP_VISUALS=1 .venv_isaacsim/bin/python experiments/29nov_v14/render_episodes.py --run debug_outputs/coevolve/v14/k5_allf \
        --gen 6 --hand dex3_left_uniform_handonly --label "Dex3 (vendor URDF)" [--want 3] [--max-episodes 40]
Writes debug_outputs/coevolve/<campaign>/videos/<run>_gen<G>_episodes/<hand>/.
"""
from __future__ import annotations

import argparse, json, os, sys, tempfile, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REASONS = ("max_successes", "timeout", "dropped", "fell", "away", "off_course")
# Render colours (30 Nov 2026, the user: vendor STL visuals render plain white, the pen grey): one colour per finger,
# the same across hands -- thumb orange, then blue, green, purple, teal, gold -- palm / wrist dark grey, pen red-orange.
THUMB_RGBA = "0.95 0.55 0.10 1"
FINGER_RGBA = ("0.18 0.45 0.90 1", "0.20 0.70 0.35 1", "0.60 0.35 0.85 1", "0.10 0.65 0.70 1", "0.85 0.75 0.20 1")
PALM_RGBA = "0.22 0.23 0.26 1"
PEN_RGB = (0.90, 0.18, 0.12)
THUMB_TIPS = {"allegro": "link_15_0", "tesollo": "ll_dg_1_4"}       # fingertips without "thumb" in the name


def spec_file(hand: str) -> Path:
    """The spec JSON behind a hand reference: a spec path, or a registered vendor name <h>_left_uniform_handonly[_tag]."""
    if hand.endswith(".spec.json"):
        return REPO / hand
    h, rest = hand.split("_left_uniform_handonly", 1)
    D = REPO / "assets/urdf/unified_dynamics_commercial_hands" / h
    return D / (f"{h}_left{rest}.spec.json" if rest else f"{h}_left.spec.json")


def render_copy(hand: str, out: Path) -> str:
    """A render-only copy of the hand's URDF + spec with per-finger visual materials (physics untouched: only <material>
    tags change, mesh paths made absolute); returns the copy's spec path (repo-relative)."""
    import xml.etree.ElementTree as ET
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    sp = spec_file(hand)
    spec = json.loads(sp.read_text())
    urdf = Path(spec["urdf"]); urdf = urdf if urdf.is_absolute() else REPO / urdf
    rs = get_robot_spec(str(sp.relative_to(REPO)) if hand.endswith(".spec.json") else hand)
    tips = list(rs.fingertip_body_names)
    vendor = Path(hand).parent.name.split("_v")[0] if hand.endswith(".spec.json") else hand.split("_left")[0]
    thumb = next((i for i, t in enumerate(tips) if "thumb" in t.lower() or t == THUMB_TIPS.get(vendor, "")), None)
    if thumb is None and hand.endswith(".spec.json") and (REPO / "assets/urdf/unified_dynamics_commercial_hands" / vendor).exists():
        vt = list(get_robot_spec(f"{vendor}_left_uniform_handonly").fingertip_body_names)   # a replica keeps the vendor's order
        thumb = next((i for i, t in enumerate(vt) if "thumb" in t.lower() or t == THUMB_TIPS.get(vendor, "")), None)
    root = ET.parse(urdf).getroot()
    child_of = {j.get("name"): j.find("child").get("link") for j in root.findall("joint")}
    kids = {}
    for j in root.findall("joint"):
        kids.setdefault(j.find("parent").get("link"), []).append(j.find("child").get("link"))
    colour = {}
    k = 0
    for fi, joints in enumerate(finger_layout(rs).fingers):
        rgba = THUMB_RGBA if fi == thumb else FINGER_RGBA[k % len(FINGER_RGBA)]
        k += fi != thumb
        stack = [child_of[rs.hand_joint_names[joints[0]]]]
        while stack:                                        # the finger's whole subtree (fixed tip links included)
            ln = stack.pop(); colour[ln] = rgba; stack += kids.get(ln, [])
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            for m in vis.findall("material"):
                vis.remove(m)
            mat = ET.SubElement(vis, "material", name=f"render_{link.get('name')}")
            ET.SubElement(mat, "color", rgba=colour.get(link.get("name"), PALM_RGBA))
            for mesh in vis.iter("mesh"):
                fn = mesh.get("filename")
                if fn and not fn.startswith(("/", "package:")):
                    mesh.set("filename", str((urdf.parent / fn).resolve()))
        for col in link.findall("collision"):
            for mesh in col.iter("mesh"):
                fn = mesh.get("filename")
                if fn and not fn.startswith(("/", "package:")):
                    mesh.set("filename", str((urdf.parent / fn).resolve()))
    d = out / "render_asset"; d.mkdir(parents=True, exist_ok=True)
    name = f"{urdf.stem}_render"
    ET.ElementTree(root).write(d / f"{name}.urdf")
    spec["urdf"] = str((d / f"{name}.urdf").relative_to(REPO))
    (d / f"{name}.spec.json").write_text(json.dumps(spec, indent=1))
    full = {link.get("name"): colour.get(link.get("name"), PALM_RGBA) for link in root.findall("link")}
    return str((d / f"{name}.spec.json").relative_to(REPO)), full


def bind_link_colours(sim_utils, colours: dict) -> int:
    """Bind one PreviewSurface per colour to every robot link prim of env 0 (the link's own prim, not an instance
    proxy, strength strongerThanDescendants): the URDF importer drops <material> on mesh visuals, and the meshes sit in
    instanced prototypes that cannot be edited -- a binding on their ancestor is inherited. Returns links coloured."""
    import omni.usd
    from pxr import Usd, UsdShade
    stage = omni.usd.get_context().get_stage()
    mats, n = {}, 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0"), Usd.TraverseInstanceProxies()):
        if prim.IsInstanceProxy() or prim.GetName() not in colours:
            continue
        rgba = colours[prim.GetName()]
        if rgba not in mats:
            path = f"/World/Looks/render_{len(mats)}"
            cfg = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(float(x) for x in rgba.split()[:3]), roughness=0.5)
            cfg.func(path, cfg)
            mats[rgba] = UsdShade.Material(stage.GetPrimAtPath(path))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats[rgba], UsdShade.Tokens.strongerThanDescendants)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--gen", type=int, required=True)
    ap.add_argument("--hand", required=True, help="a grammar spec.json, or a registered vendor name")
    ap.add_argument("--label", required=True); ap.add_argument("--want", type=int, default=3)
    ap.add_argument("--max-episodes", type=int, default=40); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=30); ap.add_argument("--res", default="640,480")
    ap.add_argument("--eye", default="0.30,-0.30,0.14")
    ap.add_argument("--deterministic", action="store_true",
                    help="the policy's mean action (no sampling noise; std ~0.47 in v14) -- every eval samples, so its own rate")
    ap.add_argument("--cam-ema", type=float, default=0.08, help="camera target smoothing per frame (1 = follow exactly)")
    ap.add_argument("--plain", action="store_true", help="no colours: the uncoloured asset (grammar hands in the template scene)")
    a = ap.parse_args()
    os.environ.setdefault("GENMECH_KEEP_VISUALS", "1")
    sys.path.insert(0, str(REPO))
    run = (REPO / a.run).resolve(); campaign = run.parent.name
    S = json.loads((run / "state.json").read_text())
    tr = Path(S["train_runs"][str(a.gen)]); tr = tr if tr.is_absolute() else REPO / tr
    hyd = tr / ".hydra/config.yaml" if (tr / ".hydra/config.yaml").exists() else tr / "rank_0/.hydra/config.yaml"
    grammar = a.hand.endswith(".spec.json") and "design" in json.loads((REPO / a.hand).read_text())
    tag = Path(a.hand).parent.name if grammar else a.hand
    if grammar and "commercial" not in a.hand:            # an own design: its finger count first (f4_g0008r04_047193)
        d_ = json.loads((REPO / a.hand).read_text())["design"]
        tag = f"f{len((d_ if isinstance(d_, dict) else json.loads(d_))['fingers'])}_{tag}"
    out = (REPO / "debug_outputs/coevolve" / campaign / "videos" / f"gen{a.gen:02d}" / tag      # by generation (30 Nov)
           / (("plain" if a.plain else "colour") + ("_mean" if a.deterministic else "")))
    out.mkdir(parents=True, exist_ok=True)
    if a.plain:                                              # the scene the training used (template) / the raw asset
        if grammar:
            grid = json.loads((run / f"gen_{a.gen:04d}/manifest.json").read_text())["grid"]
            man = out / "manifest.json"
            man.write_text(json.dumps({"generation": a.gen, "grid": grid, "hands": [{"id": tag, "spec": a.hand}]}))
            ref = f"multi:template:{man}"
        else:
            ref = f"multi:finger:{a.hand}"

    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([]); la.headless, la.enable_cameras = True, True
    app = AppLauncher(la).app  # noqa: F841
    import imageio, numpy as np, torch, yaml
    from omegaconf import OmegaConf
    from PIL import Image, ImageDraw, ImageFont
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    import isaacsimenvs  # noqa: F401
    from coevolution.eval.rl_player import RlPlayer
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    colours = {}
    if not a.plain:                                          # coloured render copy, loaded as the transfer evals load it
        rsp, colours = render_copy(a.hand, out)
        ref = f"multi:finger:{rsp}"

    W, H = (int(v) for v in a.res.split(",")); EYE = np.array([float(v) for v in a.eye.split(",")])
    full = OmegaConf.to_container(OmegaConf.load(hyd), resolve=True)
    env_d = full["env"]
    for k in ("observation_space", "state_space", "action_space"):
        env_d.pop(k, None)
    cfg = InHandOlympicsEnvCfg(); cfg.from_dict(env_d)
    cfg.hand.robot_spec = ref; cfg.scene.num_envs = 1
    cfg.reset.stagger_initial_episodes = False; cfg.reset.table_safe = True
    cfg.log.group_stats = cfg.log.design_stats = False
    cfg.seed = a.seed; cfg.viewer.resolution = (W, H)
    EnvCls = InHandOlympicsEnv
    if any(str(f).endswith("_hist") for f in cfg.obs.obs_list):      # v13 memory policies: their env, gate off
        os.environ["ALLF_ON"] = "0"
        sys.path.insert(0, str(REPO / "experiments/29nov_v13"))
        import memory_env
        EnvCls = memory_env.MemoryAllFingersEnv
    env = EnvCls(cfg, render_mode="rgb_array")
    pen = cfg.pen
    goal_vis = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/goal_pen", markers={
        "pen": sim_utils.CuboidCfg(size=(pen.length, pen.diameter, pen.diameter),
                                   visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.2), opacity=0.35))}))
    if not a.plain:                                          # the pen in a colour that stands out from hand and table
        try:
            pm = sim_utils.PreviewSurfaceCfg(diffuse_color=PEN_RGB, roughness=0.4)
            pm.func("/World/Looks/render_pen", pm)
            sim_utils.bind_visual_material("/World/envs/env_0/Pen", "/World/Looks/render_pen")
            print(f"[episodes] coloured {bind_link_colours(sim_utils, colours)} of {len(colours)} links", flush=True)
        except Exception as exc:                             # cosmetic only
            print(f"[episodes] colours not applied: {exc}", flush=True)
    obs, _ = env.reset()
    acfg = full["agent"]; acfg["params"]["config"]["multi_gpu"] = False; acfg["params"]["network"]["robot_spec"] = ref
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({"train": acfg}, f)
    player = RlPlayer(obs["policy"].shape[-1], env.action_space.shape[-1], f.name, str(run / f"gen_{a.gen:04d}/policy.pth"),
                      device=env.device, sapg_expl_coef=0.0, num_envs=1)
    torch.manual_seed(a.seed)
    try:
        big, small = ImageFont.truetype("DejaVuSans-Bold.ttf", 20), ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        big = small = ImageFont.load_default()
    origins = env.scene.env_origins

    def goal_world():
        gp = env.goal_pos.clone()
        pp, _ = env.pen_pose()
        if float((pp - env.pen.data.root_pos_w).norm(dim=-1).max()) > 0.5:
            gp = gp + origins
        return gp

    stride = max(1, int(round(1.0 / (a.fps * float(env.step_dt)))))
    eps, frames, failure_saved, t0, step, cam = [], [], False, time.time(), 0, None
    pol = f"{campaign} {run.name} gen {a.gen} policy (zero-shot{', mean action' if a.deterministic else ''})"
    for _ in range(4):
        env.render()
    while len(eps) < a.max_episodes and sum(e["goals"] > 0 for e in eps) < a.want:
        with torch.no_grad():
            act = player.get_normalized_action(obs["policy"], deterministic_actions=a.deterministic)
        obs, _, term, trunc, extras = env.step(act); step += 1
        if step % stride == 0:
            goal_vis.visualize(goal_world(), env.goal_quat)
            mid = 0.5 * (env.robot.data.body_pos_w[0, env.palm_body] + env.pen.data.root_pos_w[0]).cpu().numpy()
            cam = mid if cam is None else (1 - a.cam_ema) * cam + a.cam_ema * mid      # eased: no jolts when the pen moves
            env.sim.set_camera_view(eye=(cam + EYE).tolist(), target=cam.tolist())
            im = Image.fromarray(np.asarray(env.render())[..., :3]); d = ImageDraw.Draw(im)
            d.rectangle([0, 0, W, 54], fill=(20, 20, 20))
            d.text((10, 4), f"{a.label}   episode {len(eps) + 1}   goals: {int(env.successes[0].item())}", font=big, fill=(255, 255, 255))
            d.text((10, 31), pol, font=small, fill=(205, 205, 205))
            frames.append(np.asarray(im))
        if bool((term | trunc)[0]):
            fin = extras["episode_final"]
            g = int(float(fin["successes"][0])); why = next((r for r in REASONS if bool(fin[f"done_{r}"][0])), "?")
            eps.append({"episode": len(eps) + 1, "goals": g, "ended": why, "seconds": round(len(frames) / a.fps, 1)})
            if g > 0 or not failure_saved:
                name = f"ep{len(eps):02d}_{g}goals.mp4"
                imageio.mimwrite(out / name, frames, fps=a.fps, quality=8, macro_block_size=None)
                eps[-1]["clip"] = name
                failure_saved |= g == 0
            print(f"[episodes] {tag} episode {len(eps)}: {g} goals, {why} ({time.time() - t0:.0f} s)", flush=True)
            frames = []
    n_ok = sum(e["goals"] > 0 for e in eps)
    summ = {"hand": a.hand, "label": a.label, "policy": str(run / f"gen_{a.gen:04d}/policy.pth"), "episodes": eps,
            "episodes_with_goal": n_ok, "goals_per_episode": round(sum(e["goals"] for e in eps) / max(len(eps), 1), 3)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"[episodes] {tag}: {n_ok}/{len(eps)} episodes with a goal, {summ['goals_per_episode']} goals/ep -> {out}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
