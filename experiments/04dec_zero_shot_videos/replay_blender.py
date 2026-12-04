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
    ap.add_argument("--table", default="tslot"); ap.add_argument("--hdri", default="studio_small_09")
    ap.add_argument("--elev", type=float, default=20.0); ap.add_argument("--azim", type=float, default=-40.0)
    ap.add_argument("--dist", type=float, default=0.46); ap.add_argument("--lens", type=float, default=50.0)
    ap.add_argument("--fstop", type=float, default=5.6)
    ap.add_argument("--dz", type=float, default=-0.005, help="camera target z offset from the palm-pen midpoint")
    ap.add_argument("--cam-sigma", type=float, default=1.2, help="camera follow smoothing (s)")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rp = Replay(Path(a.npz)); Z = rp.Z
    T = len(Z["t"]); stride = max(1, int(round(1.0 / (a.fps * rp.dt))))
    steps = [s for s in range(0, T, stride) if a.start <= s * rp.dt < a.end]
    top = float(Z["table_top"])
    W, H = (int(v) for v in a.res.split(","))
    t0 = time.time()
    bl.setup_scene(preset=a.preset, resolution=(W, H), table=a.table, table_z=top, hdri=a.hdri,
                   light_target=(0, 0, top + 0.08), samples=a.samples)
    hand = bl.add_urdf(rp.urdf, colours="vendor")
    L, D = float(Z["pen_length"]), float(Z["pen_diameter"])
    if str(Z["pen_shape"]) == "capsule":
        pen = bl.add_pen(length=L - D, radius=D / 2, colour=PEN_HEX, cap_colour=PEN_HEX)
        goal = bl.add_goal_marker(length=L - D, radius=D / 2, style="ghost", colour=GOAL_HEX)
    else:
        pen = box_obj("pen", (L, D, D), PEN_HEX)
        goal = box_obj("goal", (L, D, D), GOAL_HEX, alpha=0.35, shadow=False, rough=0.25)
    # camera: follows the palm-pen midpoint, heavily smoothed (non-causal), fixed direction and distance
    palm = rp.anchor
    mid = np.array([0.5 * (Z["body_pos"][s, rp.bodies.index(palm)] + Z["pen_pos"][s]) for s in steps])
    mid[:, 2] += a.dz
    cam = gauss_smooth(mid, a.cam_sigma * a.fps)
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
        bl.orbit_camera(cam[k], a.dist, a.elev, a.azim, lens=a.lens, fstop=a.fstop)
        t1 = time.time(); bl.render(fn); times.append(time.time() - t1)
        if len(times) % 50 == 1:
            print(f"[blender] frame {k}/{len(steps)}: {times[-1]:.2f} s", flush=True)
    log = {"npz": a.npz, "urdf": str(rp.urdf), "preset": a.preset, "res": [W, H], "fps": a.fps, "stride": stride,
           "n_frames": len(steps), "rendered": len(times), "build_s": round(build, 1),
           "s_per_frame_mean": round(float(np.mean(times[1:] if len(times) > 1 else times)), 3) if times else None,
           "s_first_frame": round(times[0], 2) if times else None,
           "goals": [int(Z["goals"][s]) for s in steps], "t": [round(s * rp.dt, 4) for s in steps],
           "pen_z": [round(float(Z["pen_pos"][s, 2]) - top, 4) for s in steps],
           "camera": dict(elev=a.elev, azim=a.azim, dist=a.dist, lens=a.lens, fstop=a.fstop, table=a.table, hdri=a.hdri)}
    (out / "render_log.json").write_text(json.dumps(log))
    print(f"[blender] {len(times)} frames, {log['s_per_frame_mean']} s/frame (first {log['s_first_frame']} s, build "
          f"{build:.0f} s) -> {out}", flush=True)


if __name__ == "__main__":
    main()
