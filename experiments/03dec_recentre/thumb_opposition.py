"""Which thumb joints make the thumb oppose the fingers? (3 Dec 2026, the user). Kinematics only, at q sampled uniformly
in each joint's limits: N thumb poses, N index poses, N middle poses (each finger independent). Opposition = the thumb
tip can meet a fingertip: share of thumb poses whose tip comes within 15 mm of SOME sampled index (middle) tip, and the
closest approach. Repeated with each thumb joint locked at 0 (clamped into its limits). SHARPA from its base asset with
all 5 thumb joints (CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP), CMC_AA at the restricted -20..7.5 deg and at the real +-20 deg.
-> debug_outputs/recentre_03dec/thumb_opposition.{json,png}"""
import json, sys
from pathlib import Path
import numpy as np, yourdfpy
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
O = R / "debug_outputs/recentre_03dec"; N = 3000; rng = np.random.default_rng(0)


def setup(ref):
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    parent = {J.child: J for J in r.joint_map.values()}; act = set(s.hand_joint_names); ch = {}
    for b, o in zip(s.fingertip_body_names, s.fingertip_offsets):
        js, l = [], b
        while l in parent:
            if parent[l].name in act: js.append(parent[l])
            l = parent[l].parent
        ch[b] = (js[::-1], np.r_[o, 1.0])
    return s, r, B, c, ch


def tips(r, B, c, body, chain, offs, n, lock=None, override=None):
    js, off = chain; P = []
    for _ in range(n):
        cfg = {}
        for J in js:
            lo, hi = (override or {}).get(J.name, (J.limit.lower, J.limit.upper))
            q = rng.uniform(lo, hi)
            if lock and J.name == lock: q = float(np.clip(0.0, lo, hi))
            cfg[J.name] = q
        r.update_cfg(cfg)
        P.append(((r.get_transform(body, r.base_link) @ off)[:3] - c) @ B.T * 1000)
    return np.array(P)


def run(name, ref, thumb_key, index_key, middle_key, override=None):
    s, r, B, c, ch = setup(ref)
    tb = next(b for b in ch if thumb_key in b); ib = next(b for b in ch if index_key in b); mb = next(b for b in ch if middle_key in b)
    I = tips(r, B, c, ib, ch[ib], None, N); M = tips(r, B, c, mb, ch[mb], None, N); kI, kM = cKDTree(I), cKDTree(M)
    rows = {}; clouds = {}
    for lock in [None] + [J.name for J in ch[tb][0]]:
        T = tips(r, B, c, tb, ch[tb], None, N, lock=lock, override=override)
        dI = kI.query(T)[0]; dM = kM.query(T)[0]
        rows[lock or "none"] = dict(index_pinch=float((dI < 15).mean()), middle_pinch=float((dM < 15).mean()),
                                    index_min_mm=float(dI.min()), middle_min_mm=float(dM.min()))
        clouds[lock or "none"] = T
    print(f"\n{name}: thumb joints {[J.name for J in ch[tb][0]]}")
    print(f"  {'locked thumb joint':26s} {'pinch index':>11s} {'pinch middle':>12s} {'closest idx/mid mm':>19s}")
    for k, v in rows.items():
        print(f"  {k:26s} {v['index_pinch']:11.0%} {v['middle_pinch']:12.0%} {v['index_min_mm']:9.1f} / {v['middle_min_mm']:.1f}")
    return rows, clouds, I, M


def main():
    res = {}
    W = run("Wuji", "wuji2_left_uniform_handonly_canoncmount", "thumb", "index", "middle")
    S1 = run("SHARPA, CMC_AA restricted (-20..7.5)", "sharpa_left_uniform_handonly_canonmount", "thumb", "index", "middle")
    import math
    S2 = run("SHARPA, CMC_AA real (+-20)", "sharpa_left_uniform_handonly_canonmount", "thumb", "index", "middle",
             override={"left_thumb_CMC_AA": (-math.radians(20), math.radians(20))})
    for k, (rows, *_) in (("wuji", W), ("sharpa_restricted", S1), ("sharpa_real_cmcaa", S2)): res[k] = rows
    (O / "thumb_opposition.json").write_text(json.dumps(res, indent=1))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (title, (rows, clouds, I, M)) in zip(axes, (("Wuji", W), ("SHARPA (CMC_AA restricted)", S1), ("SHARPA (CMC_AA +-20 deg)", S2))):
        ax.scatter(I[:, 1], I[:, 2], s=1, c="#9ecae1", label="index tip"); ax.scatter(M[:, 1], M[:, 2], s=1, c="#a1d99b", label="middle tip")
        T = clouds["none"]; ax.scatter(T[:, 1], T[:, 2], s=1.5, c="#E08214", label=f"thumb tip ({rows['none']['index_pinch']:.0%} reach index)")
        ax.set_aspect("equal"); ax.set_title(title, fontsize=8); ax.set_xlabel("w (mm)", fontsize=7); ax.set_ylabel("l (mm)", fontsize=7)
        ax.legend(fontsize=6, markerscale=5, loc="lower right"); ax.plot(0, 0, "k+")
    fig.suptitle("Fingertip workspaces (palm face-on): where can the thumb tip meet the index / middle tips?", fontsize=9)
    fig.tight_layout(); fig.savefig(O / "thumb_opposition.png", dpi=160); print("->", O / "thumb_opposition.png")


if __name__ == "__main__":
    main()
