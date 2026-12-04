"""Paper / website clips of a co-evolution policy controlling a commercial hand ZERO-SHOT (4 Dec 2026).

A copy of experiments/29nov_v14/render_episodes.py (left untouched: other jobs use it), reworked in two passes:

  1. SIMULATE  --envs N parallel episodes with no rendering (fast), recording every policy step's joint positions,
               pen pose, goal pose, palm position and goal count; the training env config, the all-fingers gate off,
               sampled actions (as every transfer eval). Every finished episode goes into summary.json, so the clips
               are never read without their base rate.
  2. REPLAY    the --keep best episodes kinematically into env 0 (joint state + pen pose written, no physics step;
               the other envs hidden) and render them at --res, with a camera smoothed over the whole episode
               (non-causal, so no lag or jolts), the RTX "quality" preset, translucency on (a see-through goal ghost),
               a key light for shadows, and the hand in its VENDOR colours (the URDF's <material> / the OBJ's .mtl,
               which the URDF importer drops) or the per-finger colours (--colour links) or none (--colour plain).

Clips are written WITHOUT text overlays (clean figure assets); every clip has a .json with its per-frame goal count,
pen height and time, which compose.py uses to trim, pick stills and label the montage.

    OMNI_KIT_ACCEPT_EULA=YES GENMECH_KEEP_VISUALS=1 .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/render_zs.py \
        --run debug_outputs/coevolve/v15/evo_xsec --gen 23 --hand debug_outputs/recentre_03dec/cal2/wuji2_gkc2.spec.json \
        --name wuji --envs 32 --episodes 64 --keep 3
Writes debug_outputs/coevolve/<campaign>/videos/gen<G>/zs04dec_<name>/.
"""
from __future__ import annotations

import argparse, json, os, re, sys, tempfile, time
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REASONS = ("max_successes", "timeout", "dropped", "fell", "away", "off_course")
THUMB_RGBA = "0.95 0.55 0.10 1"
FINGER_RGBA = ("0.18 0.45 0.90 1", "0.20 0.70 0.35 1", "0.60 0.35 0.85 1", "0.10 0.65 0.70 1", "0.85 0.75 0.20 1")
PALM_RGBA = "0.22 0.23 0.26 1"
PEN_RGB = (0.90, 0.18, 0.12)
GOAL_RGB = (0.10, 0.85, 0.25)
VENDOR_DEFAULT_RGBA = "0.62 0.63 0.65 1"   # a visual with no material at all (Tesollo): brushed aluminium grey
BLACK_FLOOR = 0.035                        # Allegro's .mtl black (Kd 0.004) reads as a silhouette; lift it a little


# ----------------------------------------------------------------------------------------------- hand colours
def _mtl_colour(obj: Path) -> str | None:
    """The .obj's dominant .mtl diffuse colour (by face count), as 'r g b 1'."""
    try:
        txt = obj.read_text(errors="ignore")
    except OSError:
        return None
    mtl = re.search(r"^mtllib\s+(\S+)", txt, re.M)
    if not mtl or not (obj.parent / mtl.group(1)).exists():
        return None
    kd, cur = {}, None
    for line in (obj.parent / mtl.group(1)).read_text(errors="ignore").splitlines():
        p = line.split()
        if p[:1] == ["newmtl"]:
            cur = p[1]
        elif p[:1] == ["Kd"] and cur:
            kd[cur] = tuple(float(v) for v in p[1:4])
    faces, cur = {}, next(iter(kd), None)
    for line in txt.splitlines():
        if line.startswith("usemtl"):
            cur = line.split()[1]
        elif line.startswith("f ") and cur:
            faces[cur] = faces.get(cur, 0) + 1
    if not faces:
        return None
    if len(faces) > 1:                   # several materials in one mesh (LEAP's white-tipped fingertips): keep the
        return "native"                  # importer's own per-subset .mtl materials, unbound
    best = max(faces, key=faces.get)
    if best not in kd:
        return None
    return " ".join(f"{v:.4f}" for v in kd[best]) + " 1"


def _usd_name(stem: str) -> str:
    """The prim name the URDF importer gives a visual mesh (its file stem, made a valid USD identifier)."""
    n = re.sub(r"[^A-Za-z0-9_]", "_", stem)
    return n if not n[:1].isdigit() else "_" + n


def vendor_colours(urdf: Path) -> dict:
    """{visual prim name (mesh file stem): 'r g b a'} from the URDF's own materials: an inline <color>, a named
    top-level material, or the mesh's dominant .mtl colour; VENDOR_DEFAULT_RGBA where the vendor gives none."""
    root = ET.parse(urdf).getroot()
    named = {m.get("name"): m.find("color").get("rgba") for m in root.findall("material") if m.find("color") is not None}
    out = {}
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            mesh = vis.find(".//mesh")
            if mesh is None:
                continue
            fn = mesh.get("filename")
            m = vis.find("material")
            if m is not None and m.find("color") is not None:
                rgba = m.find("color").get("rgba")
            elif m is not None and m.get("name") in named:
                rgba = named[m.get("name")]
            elif fn.lower().endswith(".obj"):
                rgba = _mtl_colour(Path(fn) if Path(fn).is_absolute() else urdf.parent / fn)
            else:
                rgba = None
            out[_usd_name(Path(fn).stem)] = rgba or VENDOR_DEFAULT_RGBA
    return out


def link_colours(spec_path: str, urdf: Path) -> dict:
    """The per-finger colour mode of render_episodes.py (thumb orange, fingers blue/green/purple/teal/gold)."""
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    rs = get_robot_spec(spec_path)
    tips = list(rs.fingertip_body_names)
    thumb = next((i for i, t in enumerate(tips) if "thumb" in t.lower() or t in ("link_15_0", "ll_dg_1_4")), None)
    root = ET.parse(urdf).getroot()
    child_of = {j.get("name"): j.find("child").get("link") for j in root.findall("joint")}
    kids = {}
    for j in root.findall("joint"):
        kids.setdefault(j.find("parent").get("link"), []).append(j.find("child").get("link"))
    colour, k = {}, 0
    for fi, joints in enumerate(finger_layout(rs).fingers):
        rgba = THUMB_RGBA if fi == thumb else FINGER_RGBA[k % len(FINGER_RGBA)]
        k += fi != thumb
        stack = [child_of[rs.hand_joint_names[joints[0]]]]
        while stack:
            ln = stack.pop(); colour[ln] = rgba; stack += kids.get(ln, [])
    return {link.get("name"): colour.get(link.get("name"), PALM_RGBA) for link in root.findall("link")}


def _material(sim_utils, stage, mats, rgba, vendor):
    from pxr import UsdShade
    if rgba not in mats:
        rgb = [float(x) for x in rgba.split()[:3]]
        dark = max(rgb) < 0.15
        if vendor:
            rgb = [max(v, BLACK_FLOOR) for v in rgb]
        # vendor finishes: dark anodised / plastic parts a little glossy so their shape reads; light parts matte
        cfg = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(rgb),
                                          roughness=(0.35 if dark else 0.45) if vendor else 0.5,
                                          metallic=(0.2 if dark else 0.0) if vendor else 0.0)
        path = f"/World/Looks/render_{len(mats)}"
        cfg.func(path, cfg)
        mats[rgba] = UsdShade.Material(stage.GetPrimAtPath(path))
    return mats[rgba]


def bind_link_colours(sim_utils, colours: dict) -> int:
    """links mode: one PreviewSurface per colour bound (strongerThanDescendants) to every robot link prim of env 0."""
    import omni.usd
    from pxr import Usd, UsdShade
    stage = omni.usd.get_context().get_stage()
    mats, n = {}, 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0"), Usd.TraverseInstanceProxies()):
        if prim.IsInstanceProxy() or prim.GetName() not in colours:
            continue
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(_material(sim_utils, stage, mats, colours[prim.GetName()], False),
                                                     UsdShade.Tokens.strongerThanDescendants)
        n += 1
    return n


def bind_visual_colours(sim_utils, colours: dict) -> tuple[int, list]:
    """vendor mode: each visual mesh its own URDF colour. Env 0's robot 'visuals' prims are de-instanced first
    (render-only, no physics under them) so each mesh -- including those a merged fixed joint moved into its parent
    link, e.g. Allegro's white tips -- can take its own binding. Returns (bound, unmatched prim names)."""
    import omni.usd
    from pxr import Usd, UsdShade
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    vis = [p for p in Usd.PrimRange(root) if p.GetName() == "visuals"]
    for p in vis:
        if p.IsInstance():
            p.SetInstanceable(False)
    mats, n, miss = {}, 0, []
    for p in vis:
        for c in p.GetChildren():
            key = c.GetName() if c.GetName() in colours else next(
                (k for k in colours if c.GetName().startswith(k)), None)
            if key is None:
                miss.append(c.GetName()); continue
            if colours[key] == "native":
                continue
            UsdShade.MaterialBindingAPI.Apply(c).Bind(_material(sim_utils, stage, mats, colours[key], True),
                                                      UsdShade.Tokens.strongerThanDescendants)
            n += 1
    return n, miss


# ----------------------------------------------------------------------------------------------- main
def gauss_smooth(x, sigma):
    import numpy as np
    if sigma <= 0 or len(x) < 3:
        return x
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return np.stack([np.convolve(pad[:, d], k, mode="valid") for d in range(x.shape[1])], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--gen", type=int, required=True)
    ap.add_argument("--hand", required=True, help="a calibrated spec.json")
    ap.add_argument("--name", required=True, help="short tag for the output folder, e.g. wuji")
    ap.add_argument("--envs", type=int, default=32, help="parallel episodes in the simulate pass")
    ap.add_argument("--episodes", type=int, default=64, help="finished episodes to collect before replaying")
    ap.add_argument("--max-steps", type=int, default=6000, help="cap on simulate-pass policy steps")
    ap.add_argument("--keep", type=int, default=3, help="best episodes to render")
    ap.add_argument("--rank", default="goals", choices=("goals", "lift"),
                    help="goals: most goals; lift: most goals, then the highest sustained pen lift (Dex3's best try)")
    ap.add_argument("--max-seconds", type=float, default=20.0, help="render at most this much of each episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=30); ap.add_argument("--res", default="1080,1080")
    ap.add_argument("--eye", default="0.26,-0.26,0.13", help="camera offset from the (smoothed) palm-pen midpoint")
    ap.add_argument("--target-dz", type=float, default=-0.01, help="camera target offset in z")
    ap.add_argument("--cam-sigma", type=float, default=0.6, help="camera smoothing (s, Gaussian, non-causal)")
    ap.add_argument("--colour", default="vendor", choices=("vendor", "links", "plain"))
    ap.add_argument("--no-ghost", action="store_true")
    ap.add_argument("--hide-ground", action="store_true")
    ap.add_argument("--dome", type=float, default=1100.0, help="dome light intensity (the scene's is 2000: washes the table out)")
    ap.add_argument("--key", type=float, default=2600.0, help="key (distant) light intensity")
    ap.add_argument("--quality", default="quality", choices=("performance", "balanced", "quality"))
    ap.add_argument("--probe", action="store_true", help="render 3 stills of the reset pose and exit")
    ap.add_argument("--zero-pose", action="store_true", help="probe: hand joints at q = 0 (the colour check)")
    a = ap.parse_args()
    os.environ.setdefault("GENMECH_KEEP_VISUALS", "1")
    sys.path.insert(0, str(REPO))
    run = (REPO / a.run).resolve(); campaign = run.parent.name
    S = json.loads((run / "state.json").read_text())
    tr = Path(S["train_runs"][str(a.gen)]); tr = tr if tr.is_absolute() else REPO / tr
    hyd = tr / ".hydra/config.yaml" if (tr / ".hydra/config.yaml").exists() else tr / "rank_0/.hydra/config.yaml"
    out = REPO / "debug_outputs/coevolve" / campaign / "videos" / f"gen{a.gen:02d}" / f"zs04dec_{a.name}" / a.colour
    out.mkdir(parents=True, exist_ok=True)

    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([]); la.headless, la.enable_cameras = True, True
    la.rendering_mode = a.quality
    app = AppLauncher(la).app  # noqa: F841
    import imageio, numpy as np, torch, yaml
    from omegaconf import OmegaConf
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    import isaacsimenvs  # noqa: F401
    from coevolution.eval.rl_player import RlPlayer
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg

    spec = json.loads((REPO / a.hand).read_text())
    urdf = Path(spec["urdf"]); urdf = urdf if urdf.is_absolute() else REPO / urdf
    colours = {}
    if a.colour == "vendor":                 # vendor_colours.py: cal2 / vendor URDF rgba, then .mtl, then .dae
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from vendor_colours import colour_map
        colours = {k: v["rgba"] for k, v in colour_map(a.hand).items()}
    elif a.colour == "links":
        colours = link_colours(a.hand, urdf)
    ref = f"multi:finger:{a.hand}"          # as the transfer evals load it (physics identical; colours bound on the stage)

    W, H = (int(v) for v in a.res.split(",")); EYE = np.array([float(v) for v in a.eye.split(",")])
    full = OmegaConf.to_container(OmegaConf.load(hyd), resolve=True)
    env_d = full["env"]
    for k in ("observation_space", "state_space", "action_space"):
        env_d.pop(k, None)
    cfg = InHandOlympicsEnvCfg(); cfg.from_dict(env_d)
    cfg.hand.robot_spec = ref; cfg.scene.num_envs = a.envs
    cfg.reset.stagger_initial_episodes = False; cfg.reset.table_safe = True
    cfg.log.group_stats = cfg.log.design_stats = False
    cfg.seed = a.seed; cfg.viewer.resolution = (W, H)
    r = cfg.sim.render
    r.rendering_mode = a.quality; r.enable_translucency = True; r.enable_shadows = True
    r.enable_ambient_occlusion = True; r.antialiasing_mode = "DLAA"
    env = InHandOlympicsEnv(cfg, render_mode="rgb_array")
    pen = cfg.pen
    goal_vis = None
    if not a.no_ghost:
        shape = (sim_utils.CapsuleCfg(radius=pen.diameter / 2, height=pen.length - pen.diameter, axis="X",
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=GOAL_RGB, opacity=0.4))
                 if pen.shape == "capsule" else
                 sim_utils.CuboidCfg(size=(pen.length, pen.diameter, pen.diameter),
                                     visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=GOAL_RGB, opacity=0.4)))
        goal_vis = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/goal_pen", markers={"pen": shape}))
    import omni.usd
    from pxr import UsdGeom, Gf
    stage = omni.usd.get_context().get_stage()
    try:
        pm = sim_utils.PreviewSurfaceCfg(diffuse_color=PEN_RGB, roughness=0.4)
        pm.func("/World/Looks/render_pen", pm)
        sim_utils.bind_visual_material("/World/envs/env_0/Pen", "/World/Looks/render_pen")
        if a.colour == "links":
            print(f"[zs] link colours on {bind_link_colours(sim_utils, colours)} links", flush=True)
        elif a.colour == "vendor":
            n_, miss = bind_visual_colours(sim_utils, colours)
            print(f"[zs] vendor colours on {n_} visuals ({sorted(set(colours.values()))}, native = the .obj's own); unmatched {miss}", flush=True)
    except Exception as exc:
        print(f"[zs] colours not applied: {exc}", flush=True)
    # a key light (soft shadows, highlights on dark vendor finishes) on top of the scene's dome light
    stage.GetPrimAtPath("/World/Light").GetAttribute("inputs:intensity").Set(float(a.dome))
    kl = sim_utils.DistantLightCfg(intensity=a.key, angle=2.5, color=(1.0, 0.98, 0.95))
    kl.func("/World/KeyLight", kl)
    UsdGeom.Xformable(stage.GetPrimAtPath("/World/KeyLight")).AddRotateXYZOp().Set(Gf.Vec3f(35.0, 0.0, -50.0))
    if a.hide_ground:
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/ground")).MakeInvisible()

    obs, _ = env.reset()
    origins = env.scene.env_origins
    N = env.num_envs
    stride = max(1, int(round(1.0 / (a.fps * float(env.step_dt)))))
    print(f"[zs] step_dt {env.step_dt:.4f} s, frame every {stride} steps", flush=True)

    def cam_at(target):
        env.sim.set_camera_view(eye=(target + EYE).tolist(), target=target.tolist())

    def frame():
        return np.asarray(env.render())[..., :3].copy()

    if a.probe:
        from pxr import Usd, UsdShade
        with open(out / "probe_tree.txt", "w") as fh:
            for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot"), Usd.TraverseInstanceProxies()):
                b = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath() if not prim.IsInstanceProxy() else ""
                fh.write(f"{prim.GetPath()}  {prim.GetTypeName()}  inst={prim.IsInstance()}  {b}\n")
        for i in range(N):
            if i:
                UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/envs/env_{i}")).MakeInvisible()
        if a.zero_pose:
            q = env.robot.data.joint_pos[0:1].clone()
            names = list(env.robot.joint_names)
            for j, n in enumerate(names):
                if not n.startswith("wrist"):
                    q[0, j] = 0.0
            env.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=torch.tensor([0], device=env.device))
            env.sim.forward()
        mid = 0.5 * (env.robot.data.body_pos_w[0, env.palm_body] + env.pen.data.root_pos_w[0]).cpu().numpy()
        mid[2] += a.target_dz
        for k, eye in enumerate([EYE, EYE * np.array([1, -1, 1]), np.array([0.0, -0.36, 0.10])]):
            env.sim.set_camera_view(eye=(mid + eye).tolist(), target=mid.tolist())
            for _ in range(6):
                im = frame()
            imageio.imwrite(out / f"probe_{k}.png", im)
        print(f"[zs] probe stills -> {out}", flush=True)
        os._exit(0)

    acfg = full["agent"]; acfg["params"]["config"]["multi_gpu"] = False; acfg["params"]["network"]["robot_spec"] = ref
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({"train": acfg}, f)
    player = RlPlayer(obs["policy"].shape[-1], env.action_space.shape[-1], f.name, str(run / f"gen_{a.gen:04d}/policy.pth"),
                      device=env.device, sapg_expl_coef=0.0, num_envs=N)
    torch.manual_seed(a.seed)

    # ---- pass 1: simulate, record
    def snap():
        return (env.robot.data.joint_pos.detach().cpu().clone(),
                (env.pen.data.root_pos_w - origins).detach().cpu().clone(), env.pen.data.root_quat_w.detach().cpu().clone(),
                env.goal_pos.detach().cpu().clone(), env.goal_quat.detach().cpu().clone(),
                (env.robot.data.body_pos_w[:, env.palm_body] - origins).detach().cpu().clone(),
                env.successes.detach().cpu().clone().float())
    rec = [snap()]
    start = [0] * N
    eps, t0 = [], time.time()
    step = 0
    while len(eps) < a.episodes and step < a.max_steps:
        with torch.no_grad():
            act = player.get_normalized_action(obs["policy"], deterministic_actions=False)
        obs, _, term, trunc, extras = env.step(act); step += 1
        rec.append(snap())
        done = (term | trunc).nonzero(as_tuple=True)[0].tolist()
        if done:
            fin = extras["episode_final"]
            for i in done:
                g = int(float(fin["successes"][i])); why = next((r_ for r_ in REASONS if bool(fin[f"done_{r_}"][i])), "?")
                eps.append({"id": len(eps), "env": i, "first": start[i], "last": step - 1, "goals": g, "ended": why,
                            "seconds": round((step - start[i]) * float(env.step_dt), 2)})
                start[i] = step
        if step % 200 == 0:
            print(f"[zs] step {step}: {len(eps)} episodes, {time.time() - t0:.0f} s", flush=True)
    goals = np.array([e["goals"] for e in eps])
    print(f"[zs] simulated {len(eps)} episodes in {time.time() - t0:.0f} s: {goals.mean():.2f} goals/ep, "
          f"{(goals > 0).mean():.0%} with >= 1 goal, max {goals.max()}", flush=True)
    Q = torch.stack([s[0] for s in rec]); PP = torch.stack([s[1] for s in rec]); PQ = torch.stack([s[2] for s in rec])
    GP = torch.stack([s[3] for s in rec]); GQ = torch.stack([s[4] for s in rec]); PALM = torch.stack([s[5] for s in rec])
    SUC = torch.stack([s[6] for s in rec])
    top = float(cfg.table.top_height)

    def lift_score(e):
        z = PP[e["first"]:e["last"] + 1, e["env"], 2].numpy() - top
        return float(np.sort(z)[-max(1, len(z) // 4):].mean())      # mean of the top quarter of pen heights
    for e in eps:
        e["pen_lift_m"] = round(lift_score(e), 4)
    key = (lambda e: (e["goals"], e["pen_lift_m"])) if a.rank == "lift" else (lambda e: (e["goals"], -e["seconds"]))
    chosen = sorted(eps, key=key, reverse=True)[:a.keep]

    # ---- pass 2: replay chosen episodes into env 0, rendered
    for i in range(1, N):
        UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/envs/env_{i}")).MakeInvisible()
    o0 = origins[0:1]
    zeros_q = torch.zeros_like(Q[0, 0:1]).to(env.device)
    rid = torch.tensor([0], device=env.device)
    for rank, e in enumerate(chosen):
        i, s0 = e["env"], e["first"]
        s1 = min(e["last"], s0 + int(a.max_seconds / float(env.step_dt)))
        steps = list(range(s0, s1 + 1, stride))
        mid = 0.5 * (PALM[steps, i] + PP[steps, i]).numpy() + o0[0].cpu().numpy()
        mid[:, 2] += a.target_dz
        cam = gauss_smooth(mid, a.cam_sigma * a.fps)
        frames, meta = [], []
        for k, t in enumerate(steps):
            env.robot.write_joint_state_to_sim(Q[t, i:i + 1].to(env.device), zeros_q, env_ids=rid)
            pose = torch.cat([PP[t, i:i + 1].to(env.device) + o0, PQ[t, i:i + 1].to(env.device)], -1)
            env.pen.write_root_pose_to_sim(pose, env_ids=rid)
            env.sim.forward()
            if goal_vis is not None:
                goal_vis.visualize(GP[t, i:i + 1].to(env.device) + o0, GQ[t, i:i + 1].to(env.device))
            cam_at(cam[k])
            if k == 0:
                for _ in range(8):
                    env.render()
            frames.append(frame())
            meta.append({"t": round(k / a.fps, 3), "goals": int(SUC[t, i]),
                         "pen_z": round(float(PP[t, i, 2]) - top, 4)})
        g_clip = max(m["goals"] for m in meta)
        name = f"rank{rank + 1}_ep{e['id']:03d}_{e['goals']}goals"
        imageio.mimwrite(out / f"{name}.mp4", frames, fps=a.fps, quality=9, macro_block_size=None)
        (out / f"{name}.json").write_text(json.dumps({**e, "goals_in_render": g_clip, "fps": a.fps, "frames": meta}))
        e["clip"] = f"{name}.mp4"
        print(f"[zs] rendered {name} ({len(frames)} frames, {g_clip} goals in render)", flush=True)
    summ = {"hand": a.hand, "name": a.name, "generation": a.gen, "colour": a.colour,
            "policy": str(run / f"gen_{a.gen:04d}/policy.pth"), "seed": a.seed, "envs": N,
            "episodes": len(eps), "goals_per_episode": round(float(goals.mean()), 3),
            "share_with_goal": round(float((goals > 0).mean()), 3),
            "goal_histogram": {int(k): int((goals == k).sum()) for k in np.unique(goals)},
            "rendered": [e for e in chosen], "all_episodes": eps}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"[zs] {a.name} gen {a.gen}: {summ['goals_per_episode']} goals/ep, {summ['share_with_goal']:.0%} >= 1 goal "
          f"over {len(eps)} episodes -> {out}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
