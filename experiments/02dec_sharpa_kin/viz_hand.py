"""Kinematics walk-through figures for a vendor hand (2 Dec 2026, the user: "understand the sharpa kinematics ... with
visuals"). Palm frame of the calibrated hand: x = grasp normal (fingers curl towards +x; the pen sits 135 mm out along
+x), y = across the palm, z = along the fingers. Collision meshes as grey points, each hand joint as a dot with its axis
(blue: flexion-like = axis ~ y; red: abduction-like = axis ~ x; green: other / twist), the pen as a box.
    .venv_isaacsim/bin/python experiments/02dec_sharpa_kin/viz_hand.py <hand ref> <out.png> [JOINT=deg ...]"""
import json, sys
from pathlib import Path
import numpy as np, yourdfpy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R / "experiments/01dec_calibration_audit")]
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
from isaacsimenvs.common.robots.finger_layout import finger_layout  # noqa: E402
import trimesh  # noqa: E402


def tip_points(urdf_path, link, r):
    """A link's collision vertices in its own frame (copied from experiments/01dec_calibration_audit/tip_check.py, whose
    import runs that script's main loop)."""
    pts = []
    for c in r.link_map[link].collisions:
        g = c.geometry; T = c.origin if c.origin is not None else np.eye(4)
        if g.mesh is not None:
            p = Path(g.mesh.filename); p = p if p.is_absolute() else Path(urdf_path).parent / p
            V = trimesh.load(str(p), force="mesh").vertices * (np.array(g.mesh.scale) if g.mesh.scale is not None else 1)
        elif g.box is not None:
            e = np.array(g.box.size) / 2; V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * e
        elif g.sphere is not None:
            V = trimesh.creation.icosphere(radius=g.sphere.radius).vertices
        elif g.cylinder is not None:
            V = trimesh.creation.cylinder(radius=g.cylinder.radius, height=g.cylinder.length).vertices
        else:
            continue
        pts.append((T[:3, :3] @ np.asarray(V).T).T + T[:3, 3])
    return np.concatenate(pts) if pts else None


def load(ref, overrides=None):
    s = get_robot_spec(ref)
    r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    cfg = {n: 0.0 for n in r.actuated_joint_names}
    for k, v in (overrides or {}).items():
        cfg[k] = np.radians(v)
    r.update_cfg(cfg)
    T = lambda link: r.get_transform(link, r.base_link)  # noqa: E731
    pts = []
    for link in r.link_map:
        P = tip_points(s.urdf_path, link, r)
        if P is not None:
            M = T(link); pts.append((M[:3, :3] @ P.T).T + M[:3, 3])
    J = {j.name: j for j in r.robot.joints}
    joints = []
    for fi, js in enumerate(finger_layout(s).fingers):
        for j in js:
            n = s.hand_joint_names[j]; jj = J[n]; M = T(jj.child)
            joints.append((fi, n, M[:3, 3], M[:3, :3] @ np.asarray(jj.axis, float)))
    tips = [T(t)[:3, :3] @ np.asarray(o) + T(t)[:3, 3] for t, o in zip(s.fingertip_body_names, s.fingertip_offsets)]
    return s, np.concatenate(pts) * 1000, joints, np.array(tips) * 1000


def kind(a):
    a = np.abs(a / np.linalg.norm(a))
    return "flex" if a[1] > 0.8 else ("abd" if a[0] > 0.8 else "other")


COL = {"flex": "#2C7BB6", "abd": "#D7301F", "other": "#1a9850"}
VIEWS = [("front (looking along -x, from the pen)", 1, 2), ("side (x = grasp normal, pen to the right)", 0, 2), ("end (looking down the fingers)", 1, 0)]


def draw(axs, s, pts, joints, tips, alpha=0.25, label_joints=True):
    for ax, (title, a, b) in zip(axs, VIEWS):
        sub = pts[:: max(1, len(pts) // 6000)]
        ax.scatter(sub[:, a], sub[:, b], s=0.4, c="#9a9aa0", alpha=alpha, lw=0)
        for fi, n, p, ax_ in joints:
            p = p * 1000; k = kind(ax_)
            ax.plot(p[a], p[b], "o", color=COL[k], ms=3)
            ax.annotate("", xy=(p[a] + 18 * ax_[a], p[b] + 18 * ax_[b]), xytext=(p[a], p[b]), arrowprops=dict(arrowstyle="-|>", color=COL[k], lw=0.8))
            if label_joints and ("thumb" in n or "pinky_CMC" in n or "TH" in n):
                ax.text(p[a] + 3, p[b] - 6, n.replace("left_", ""), fontsize=4.5, color=COL[k])
        ax.plot(tips[:, a], tips[:, b], "k*", ms=4)
        # pen: a 160 x 20 x 20 mm box at x = 135 mm (palm centre at the origin), lying along y
        box = {0: (125, 145), 1: (-80, 80), 2: (-10, 10)}
        (x0, x1), (y0, y1) = box[a], box[b]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color="#E9967A", alpha=0.5, lw=0))
        ax.set_title(title, fontsize=6.5, loc="left"); ax.set_aspect("equal"); ax.tick_params(labelsize=5)
        ax.set_xlabel("xyz"[a] + " (mm)", fontsize=6); ax.set_ylabel("xyz"[b] + " (mm)", fontsize=6)


if __name__ == "__main__":
    ref, out = sys.argv[1], sys.argv[2]
    ov = dict((kv.split("=")[0], float(kv.split("=")[1])) for kv in sys.argv[3:])
    s, pts, joints, tips = load(ref, ov)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6))
    draw(axs, s, pts, joints, tips)
    fig.suptitle(f"{ref}  {ov or 'rest pose (all joints 0)'}  |  blue flexion-like, red abduction-like, green other; * fingertips; salmon = pen",
                 fontsize=7, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(out, dpi=180); print(out)
