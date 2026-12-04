"""Joint-sign sanity check (3 Dec 2026, the user: "something is off in the sharpa video"): Wuji vs re-centred SHARPA at
q = 0, every actuated joint at +45 deg, and every joint at -30 deg (clamped to its limits). Under the grammar convention
+q on a flexion joint curls the finger toward the grasp side (+n, toward the pen) and +q on a spread joint moves it to +w.
Side view (l, n) and front view (w, l), pen at +n 135 mm. -> debug_outputs/recentre_03dec/pose_signs.png"""
import sys
from pathlib import Path
import numpy as np, yourdfpy, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R / "experiments/02dec_sharpa_kin"), str(R)]
import viz_recentre as V  # noqa: E402
import fig_human_vs_evolved as F  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
O = R / "debug_outputs/recentre_03dec"
HANDS = [("Wuji", "wuji2_left_uniform_handonly_canoncmount", "#E08214"), ("SHARPA re-centred", str(O / "sharpa_mid.spec.json"), "#2C7BB6")]


def tris_at(ref, deg):
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    cfg = {}
    for j in s.hand_joint_names:
        lim = r.joint_map[j].limit; q = np.radians(deg)
        if lim is not None and lim.lower is not None: q = float(np.clip(q, lim.lower, lim.upper))
        cfg[j] = q
    r.update_cfg(cfg)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    out = []
    for link, L in r.link_map.items():
        M = r.get_transform(link, r.base_link)
        for col in L.collisions:
            m = F.mesh_of(col.geometry, s.urdf_path)
            if m is None: continue
            T = col.origin if col.origin is not None else np.eye(4)
            Vv = (M[:3, :3] @ (T[:3, :3] @ m.vertices.T + T[:3, 3:4]) + M[:3, 3:4]).T
            out.append(((Vv - c) @ B.T * 1000)[m.faces])
    return np.concatenate(out)


def main():
    poses = [(0, "q = 0"), (45, "every joint +45 deg"), (-30, "every joint -30 deg")]
    fig, axes = plt.subplots(2, 2 * len(poses), figsize=(15, 6))
    for i, (name, ref, col) in enumerate(HANDS):
        for k, (deg, lab) in enumerate(poses):
            T = tris_at(ref, deg)
            a, b = axes[i, 2 * k], axes[i, 2 * k + 1]
            V.poly(a, T, 2, 0, col); V.poly(b, T, 1, 2, col)
            a.add_patch(plt.Circle((0, 135), 6, color="#333")); a.set_xlim(-110, 180); a.set_ylim(-80, 160); a.invert_yaxis()
            b.set_xlim(-140, 110); b.set_ylim(-110, 180)
            for ax in (a, b):
                ax.set_aspect("equal"); ax.tick_params(labelsize=5); ax.plot(0, 0, "k+", ms=8)
            a.set_title(f"{name}: {lab}\nside (l right, pen below)", fontsize=6.5); b.set_title("front (w, l)", fontsize=6.5)
    fig.suptitle("+q should curl fingers DOWN toward the pen (+n) in the side views", fontsize=8)
    fig.tight_layout(); fig.savefig(O / "pose_signs.png", dpi=160); print("->", O / "pose_signs.png")


if __name__ == "__main__":
    main()
