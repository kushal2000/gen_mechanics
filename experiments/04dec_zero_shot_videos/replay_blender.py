"""Re-render a recorded zero-shot episode (record_zs.py npz) photoreal in Blender with the shared look
(plot_figures/_tools/blender_look.py), 4 Dec 2026.

The hand is the calibrated (cal2) URDF the policy ran on, with vendor colours (render_urdfs/<hand>.urdf,
make_render_urdfs.py); every link is placed at its recorded Isaac world pose (links Isaac merged away -- fixed joints
such as Allegro's tips -- by the URDF's own kinematics from the recorded joint angles, anchored on a recorded link).
The pen and the goal ghost keep the sim's colours (pen red-orange, goal translucent green) and shape.

    experiments/04dec_hand_renders/.venv_bpy/bin/python experiments/04dec_zero_shot_videos/replay_blender.py \
        --npz experiments/04dec_zero_shot_videos/replays/wuji_gen23/<ep>.npz --out <frames dir> [--preset fast]
        [--start 0 --end 20] [--frames 0,90,180 (stills only)] [--res 1920,1080]
Writes <out>/00000.png ... and <out>/render_log.json (per-frame time, camera).
"""
from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "plot_figures/_tools"))
import blender_look as bl  # noqa: E402

PEN_HEX = "#E62E1F"      # the sim pen (0.90, 0.18, 0.12)
GOAL_HEX = "#1AE633"     # the sim goal ghost (0.10, 0.90, 0.20)


def gauss_smooth(x, sigma):
    if sigma <= 0 or len(x) < 3:
        return x
    r = int(3 * sigma); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return np.stack([np.convolve(pad[:, d], k, mode="valid") for d in range(x.shape[1])], 1)


def box_obj(name, size, hexcol, alpha=1.0, shadow=True, rough=0.35):
    """A rounded box along local +X (the sim's box pen: length x diameter x diameter)."""
    bpy = bl._bpy(); e = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(e)
    V, F, b = bl._prim("box", dict(size=" ".join(str(s) for s in size)))
    ob = bl._mesh_obj(name + "_body", V, F, bl.pbr(name + "_mat", hexcol, "plastic", rough=rough, alpha=alpha), e,
                      np.eye(4), bevel=min(size) * 0.12)
    ob.visible_shadow = shadow
    return e


class Replay:
    def __init__(self, npz: Path, hand_urdf: Path | None = None):
        Z = np.load(npz, allow_pickle=False)
        self.Z = Z; self.meta = json.loads(str(Z["meta"]))
        self.name = self.meta["name"]
        self.urdf = hand_urdf or HERE / "render_urdfs" / f"{self.name}.urdf"
        if hand_urdf is None and not self.urdf.exists():         # a grammar design: its own URDF (meta["urdf"])
            self.urdf = REPO / self.meta["urdf"]
        self.kin = bl.Hand(self.urdf)
        self.bodies = [str(b) for b in Z["body_names"]]
        self.joints = [str(j) for j in Z["joint_names"]]
        self.dt = float(self.meta["dt"])
        self.anchor = next(b for b in self.bodies if b in self.kin.links)

    def link_poses(self, t: int) -> dict:
        Z = self.Z
        W = {b: bl.pose_matrix(Z["body_pos"][t, k], Z["body_quat"][t, k]) for k, b in enumerate(self.bodies)
             if b in self.kin.links}
        q = {j: float(Z["joint_pos"][t, k]) for k, j in enumerate(self.joints)}
        Wfk, _ = self.kin.fk(q)
        base = W[self.anchor] @ np.linalg.inv(Wfk[self.anchor])
        for l in self.kin.links:
            if l not in W:
                W[l] = base @ Wfk[l]
        return W


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="fast"); ap.add_argument("--res", default="1920,1080")
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--frames", default=None, help="comma list of output-frame indices (stills only)")
    ap.add_argument("--table-size", default="sim", help="table top x,y (m); 'sim' = the recorded env table (0.8 x 0.8)")
    ap.add_argument("--no-goal", action="store_true", help="hide the goal ghost (same camera: the fit ignores it)")
    ap.add_argument("--no-floor", action="store_true", help="no floor at z = 0 under the table (the sim's ground plane)")
    ap.add_argument("--fit-margin", type=float, default=0.06,
                    help="world view: margin kept free around the hand + pen extent (fraction of the half-frame)")
    ap.add_argument("--table", default="matte"); ap.add_argument("--hdri", default="studio_small_09")
    ap.add_argument("--view", default="world", choices=("world", "fig1", "fig1_hand", "front_thumb", "front_pinky", "thumb_side", "front"),
                    help="fixed camera direction, from the hand's own frame: front = where the fingers point, thumb = "
                         "the thumb's side; front_thumb = the 3/4 view between them")
    ap.add_argument("--elev", type=float, default=18.0, help="camera elevation above the horizontal (deg)")
    ap.add_argument("--azim-offset", type=float, default=0.0, help="extra azimuth (deg)")
    ap.add_argument("--orbit", type=float, default=0.0, help="slow orbit: total azimuth sweep over the clip (deg)")
    ap.add_argument("--lens", type=float, default=50.0); ap.add_argument("--fstop", type=float, default=8.0)
    ap.add_argument("--margin", type=float, default=0.10, help="framing margin (fraction)")
    ap.add_argument("--eye", default="0.30,-0.30,0.14",
                    help="fig1 view: WORLD eye offset from the target (render_episodes.py's --eye, the Fig. 1 tiles)")
    ap.add_argument("--cam-ema", type=float, default=0.08,
                    help="fig1 view: target = EMA (per 30 fps frame) of the palm-pen midpoint, as render_episodes.py")
    ap.add_argument("--fig1-theta", type=float, default=20.0,
                    help="fig1_hand view: the eye's horizontal direction, from the hand's thumb side rotated this many "
                         "deg toward its front (fingertip) side; same elevation / distance as the Fig. 1 offset")
    ap.add_argument("--fig1-lens", type=float, default=38.0,
                    help="fig1 views: 16:9 lens giving the Fig. 1 tiles' framing (matched by eye, fig1_angle_match.png)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--urdf", default=None, help="hand URDF (default render_urdfs/<name>.urdf, else the npz's own)")
    ap.add_argument("--colours", default=None, choices=("vendor", "jointkind", "paper", "single"),
                    help="default: vendor for render_urdfs/ hands, jointkind (the grammar look) otherwise")
    ap.add_argument("--palette", default="",
                    help="colours='paper' overrides for the 3D render, e.g. tip=#E0A410,palm=#74747A (lit surfaces "
                         "read lighter than the figures' flat fills)")
    ap.add_argument("--look", default=None, help="AgX look (default blender_look's 'AgX - Medium High Contrast')")
    ap.add_argument("--exposure", type=float, default=0.0)
    ap.add_argument("--pen-hex", default=PEN_HEX, help=f"pen colour (default the sim's {PEN_HEX})")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rp = Replay(Path(a.npz), Path(a.urdf) if a.urdf else None); Z = rp.Z
    colours = a.colours or ("vendor" if rp.urdf.parent == HERE / "render_urdfs" else "jointkind")
    T = len(Z["t"]); stride = max(1, int(round(1.0 / (a.fps * rp.dt))))
    steps = [s for s in range(0, T, stride) if a.start <= s * rp.dt < a.end]
    top = float(Z["table_top"])
    W, H = (int(v) for v in a.res.split(","))
    t0 = time.time()
    bl.setup_scene(preset=a.preset, resolution=(W, H), table=a.table, table_z=top, hdri=a.hdri,
                   table_size=(tuple(float(v) for v in Z["table_size"][:2]) if a.table_size == "sim"
                               else tuple(float(v) for v in a.table_size.split(","))),
                   light_target=(0, 0, top + 0.08), samples=a.samples,
                   **({"look": a.look} if a.look else {}), exposure=a.exposure)
    if not a.no_floor:                    # the sim's ground plane: a warm grey studio floor at z = 0, far under the table
        V = np.array([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], float)
        bl._mesh_obj("floor", V, [[0, 1, 2, 3]], bl.pbr("floor", "#5E5A56", "rubber", rough=0.8))
    pal = dict(kv.split("=") for kv in a.palette.replace("+", ",").split(",") if kv) or None   # "+" also separates (sbatch --export splits on commas)
    hand = bl.add_urdf(rp.urdf, colours=colours, palette=pal)
    L, D = float(Z["pen_length"]), float(Z["pen_diameter"])
    if str(Z["pen_shape"]) == "capsule":
        pen = bl.add_pen(length=L - D, radius=D / 2, colour=PEN_HEX, cap_colour=PEN_HEX)
        goal = bl.add_goal_marker(length=L - D, radius=D / 2, style="ghost", colour=GOAL_HEX)
    else:
        pen = box_obj("pen", (L, D, D), a.pen_hex)
        goal = box_obj("goal", (L, D, D), GOAL_HEX, alpha=0.35, shadow=False, rough=0.25)
    if a.no_goal:                        # user, 4 Dec: a version with no goal ghost (hand, pen, table, scene only)
        for ob in [o for g_ in (goal if isinstance(goal, (list, tuple)) else [goal]) for o in [g_, *g_.children_recursive]]:
            ob.hide_render = True; ob.hide_viewport = True
    if a.view == "fig1_hand":            # the Fig. 1 offset's elevation and distance, its azimuth from the hand's frame
        spec = json.loads((REPO / rp.meta["hand"]).read_text())
        tips = [t for t in spec["fingertip_body_names"] if t in rp.kin.links]
        thumb = spec.get("thumb_tip") if spec.get("thumb_tip") in rp.kin.links else tips[0]
        palm_l = spec["palm_body"] if spec.get("palm_body") in rp.kin.links else rp.anchor
        fw, th = np.zeros(3), np.zeros(3)
        for s_ in steps[::max(1, len(steps) // 20)]:
            Wl = rp.link_poses(s_); tp = np.array([Wl[t][:3, 3] for t in tips])
            fw += tp.mean(0) - Wl[palm_l][:3, 3]; th += Wl[thumb][:3, 3] - Wl[palm_l][:3, 3]
        fw[2] = 0; fw /= np.linalg.norm(fw)
        th -= fw * (th @ fw); th[2] = 0; th /= np.linalg.norm(th)
        E0 = np.array([float(v) for v in a.eye.split(",")]); hz = np.linalg.norm(E0[:2])
        tr = math.radians(a.fig1_theta); hd = math.cos(tr) * th + math.sin(tr) * fw
        a.eye = ",".join(str(v) for v in (hz * hd[0], hz * hd[1], E0[2]))
    if a.view == "world":
        # ONE world-frame direction for every hand (Fig. 1's eye offset 0.30, -0.30, 0.14: 18 deg up, from +x/-y), the
        # target an EMA (0.08 / frame) of the palm-pen midpoint as in render_episodes.py, and per hand the smallest
        # distance at which every hand mesh and the pen stay inside the frame (with --fit-margin) at every sampled
        # frame of the rendered range -- nothing leaves the frame; the grasp fills what the hand's extent allows.
        spec = json.loads((REPO / rp.meta["hand"]).read_text())
        pb = rp.bodies.index(spec["palm_body"]) if spec.get("palm_body") in rp.bodies else rp.bodies.index(rp.anchor)
        EYE = np.array([float(v) for v in a.eye.split(",")])
        cams, c = {}, None
        for s_ in range(0, T, stride):
            mid = 0.5 * (Z["body_pos"][s_, pb] + Z["pen_pos"][s_])
            c = mid if c is None else (1 - a.cam_ema) * c + a.cam_ema * mid
            cams[s_] = c.copy()
        f = EYE / np.linalg.norm(EYE)                               # target -> eye
        right = np.cross(-f, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, -f)
        lens = a.fig1_lens
        tu = (18.0 / lens) * (1 - a.fit_margin); tv = tu * H / W
        need = 0.0
        for s_ in steps[::max(1, len(steps) // 60)]:
            hand.set_link_poses(rp.link_poses(s_))
            M = bl.pose_matrix(Z["pen_pos"][s_], Z["pen_quat"][s_])
            pen_pts = np.array([(M @ np.array([x, y, z, 1]))[:3] for x in (-L / 2, L / 2) for y in (-D / 2, D / 2)
                                for z in (-D / 2, D / 2)])
            rel = np.concatenate([bl.robot_points(hand), pen_pts]) - cams[s_]
            u, v, w = rel @ right, rel @ up, rel @ f
            need = max(need, float(np.max(w + np.abs(u) / tu)), float(np.max(w + np.abs(v) / tv)))
        dist = need
        EYE = f * dist
        azim, target = math.degrees(math.atan2(f[0], -f[1])), None
    elif a.view in ("fig1", "fig1_hand"):
        # Fig. 1's camera (render_episodes.py): eye = target + a fixed WORLD offset; target = the palm body / pen-root
        # midpoint, eased with an EMA of 0.08 per rendered frame from the episode's first frame (causal, as there).
        spec = json.loads((REPO / rp.meta["hand"]).read_text())
        pb = rp.bodies.index(spec["palm_body"]) if spec.get("palm_body") in rp.bodies else rp.bodies.index(rp.anchor)
        EYE = np.array([float(v) for v in a.eye.split(",")])
        all_steps = list(range(0, T, stride)); cams, c = {}, None
        for s_ in all_steps:
            mid = 0.5 * (Z["body_pos"][s_, pb] + Z["pen_pos"][s_])
            c = mid if c is None else (1 - a.cam_ema) * c + a.cam_ema * mid
            cams[s_] = c.copy()
        azim, dist, target = math.degrees(math.atan2(EYE[0], -EYE[1])), float(np.linalg.norm(EYE)), None
        lens = a.fig1_lens
    else:
        cams, lens = None, a.lens
        # camera: FIXED per episode. Direction from the hand's own frame (the wrist never rotates): forward = palm ->
        # fingertips, thumb side = the thumb tip's side of that axis (horizontal parts). Distance and target from
        # frame_points over the whole clip: every hand mesh, the pen and the goal ghost at ~0.25 s intervals.
        spec = json.loads((REPO / rp.meta["hand"]).read_text())
        tips = [t for t in spec["fingertip_body_names"] if t in rp.kin.links]
        thumb = spec.get("thumb_tip") if spec.get("thumb_tip") in rp.kin.links else None
        palm_l = spec["palm_body"] if spec.get("palm_body") in rp.kin.links else rp.anchor
        samp = steps[::max(1, len(steps) // 30)]
        fw, th, P = np.zeros(3), np.zeros(3), []
        for s_ in samp:
            Wl = rp.link_poses(s_); pp = Wl[palm_l][:3, 3]; tp = np.array([Wl[t][:3, 3] for t in tips])
            fw += tp.mean(0) - pp
            if thumb:
                th += Wl[thumb][:3, 3] - tp.mean(0)
            hand.set_link_poses(Wl); P.append(bl.robot_points(hand))
            for key, qk in (("pen_pos", "pen_quat"), ("goal_pos", "goal_quat")):
                M = bl.pose_matrix(Z[key][s_], Z[qk][s_])
                P.append(np.array([(M @ np.array([x, 0, 0, 1]))[:3] for x in (-L / 2, L / 2)]))
        P = np.concatenate(P)
        fw[2] = 0; fw /= np.linalg.norm(fw) + 1e-9
        th -= fw * (th @ fw); th[2] = 0
        th = th / (np.linalg.norm(th) + 1e-9) if np.linalg.norm(th) > 1e-6 else np.cross([0, 0, 1], fw)
        vd = {"front": fw, "front_thumb": fw + th, "front_pinky": fw - th, "thumb_side": 0.35 * fw + th}[a.view]
        vd = vd / np.linalg.norm(vd)
        azim = math.degrees(math.atan2(vd[0], -vd[1])) + a.azim_offset
        target, dist = bl.frame_points(P, a.elev, azim, lens=a.lens, margin=a.margin, fit="square", aspect=W / H)
        target = np.asarray(target, float)
    build = time.time() - t0
    pick = [int(v) for v in a.frames.split(",")] if a.frames else range(len(steps))
    times = []
    for k in pick:
        s = steps[k]; fn = out / f"{k:05d}.png"
        if a.skip_existing and fn.exists():
            continue
        hand.set_link_poses(rp.link_poses(s))
        bl.set_pose(pen, bl.pose_matrix(Z["pen_pos"][s], Z["pen_quat"][s]))
        bl.set_pose(goal, bl.pose_matrix(Z["goal_pos"][s], Z["goal_quat"][s]))
        if cams is not None:
            bl.look_at(cams[s] + EYE, cams[s], lens=lens, fstop=a.fstop)
        else:
            az = azim + (a.orbit * (k / max(len(steps) - 1, 1) - 0.5) if a.orbit else 0.0)
            bl.orbit_camera(target, dist, a.elev, az, lens=lens, fstop=a.fstop)
        t1 = time.time(); bl.render(fn); times.append(time.time() - t1)
        if len(times) % 50 == 1:
            print(f"[blender] frame {k}/{len(steps)}: {times[-1]:.2f} s", flush=True)
    log = {"npz": a.npz, "urdf": str(rp.urdf), "preset": a.preset, "res": [W, H], "fps": a.fps, "stride": stride,
           "n_frames": len(steps), "rendered": len(times), "build_s": round(build, 1),
           "s_per_frame_mean": round(float(np.mean(times[1:] if len(times) > 1 else times)), 3) if times else None,
           "s_first_frame": round(times[0], 2) if times else None,
           "goals": [int(Z["goals"][s]) for s in steps], "t": [round(s * rp.dt, 4) for s in steps],
           "pen_z": [round(float(Z["pen_pos"][s, 2]) - top, 4) for s in steps],
           "camera": dict(view=a.view, elev=a.elev, azim=round(azim, 2), orbit=a.orbit, dist=round(dist, 4),
                          eye=",".join(f"{v:.4f}" for v in EYE) if cams is not None else None,
                          cam_ema=a.cam_ema if cams is not None else None,
                          target=None if target is None else [round(float(v), 4) for v in target], lens=lens, fstop=a.fstop, table=a.table,
                          hdri=a.hdri, margin=a.margin)}
    (out / "render_log.json").write_text(json.dumps(log))
    print(f"[blender] {len(times)} frames, {log['s_per_frame_mean']} s/frame (first {log['s_first_frame']} s, build "
          f"{build:.0f} s) -> {out}", flush=True)


if __name__ == "__main__":
    main()
