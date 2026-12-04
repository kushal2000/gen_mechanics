"""Which evolved designs are closest to the human-like commercial hands? (2 Dec 2026, for "we also recover human designs")

Each hand -> a point set in its own palm frame (n = grasp normal, w = across, l = along the fingers), at rest:
  * every actuated joint's origin with its axis,  * every fingertip.
Positions are divided by the hand's mean fingertip distance from the palm centre (shape, not size: our hands are larger).
Only designs with the hand's finger count compete (Chamfer alone lets a 2-finger design "match" a 4-finger hand).
Distance(H, D) = Chamfer(tips) + Chamfer(joints, cost |dp| + 0.5 (1 - |a.a'|)), symmetric, minimised over rotations of D
about the palm normal (10 deg steps). Population: every trained design of v15/evo_xsec gen 16 (4,096).
    .venv_isaacsim/bin/python experiments/02dec_sharpa_kin/human_similarity.py   -> human_similarity.json
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
GEN = 16
RUN = R / "debug_outputs/coevolve/v15/evo_xsec"
HUMAN = {"LEAP": "leap_left_uniform_handonly_canoncmount_abd30", "Allegro": "allegro_left_uniform_handonly_canoncmount",
         "Wuji": "wuji2_left_uniform_handonly_canoncmount", "SHARPA": "sharpa_left_uniform_handonly_canonmount"}
OUT = Path(__file__).with_name("human_similarity.json")


def descriptor(ref):
    import yourdfpy
    from isaacsimenvs.common.robots import get_robot_spec
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]
    B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    pf = lambda x: (np.asarray(x) - c) @ B.T                      # noqa: E731  base -> palm frame
    P, A = [], []
    for j in s.hand_joint_names:
        J = r.joint_map[j]; M = r.get_transform(J.child, r.base_link)
        P.append(pf(M[:3, 3])); A.append(B @ (M[:3, :3] @ np.asarray(J.axis, float)))
    T = [pf((r.get_transform(b, r.base_link) @ np.r_[o, 1.0])[:3]) for b, o in zip(s.fingertip_body_names, s.fingertip_offsets)]
    P, A, T = np.array(P), np.array(A), np.array(T)
    sc = np.linalg.norm(T, axis=1).mean()
    return P / sc, A / np.linalg.norm(A, axis=1, keepdims=True), T / sc


ANG = np.deg2rad(np.arange(0, 360, 10))
ROT = np.stack([np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]) for t in ANG])  # about n


def chamfer(C):
    return 0.5 * (C.min(-1).mean(-1) + C.min(-2).mean(-1))


def dist(h, d):
    (P1, A1, T1), (P2, A2, T2) = h, d
    P2r = np.einsum("kij,nj->kni", ROT, P2); A2r = np.einsum("kij,nj->kni", ROT, A2); T2r = np.einsum("kij,nj->kni", ROT, T2)
    ct = np.linalg.norm(T1[None, :, None] - T2r[:, None], axis=-1)
    cj = np.linalg.norm(P1[None, :, None] - P2r[:, None], axis=-1) + 0.5 * (1 - np.abs(np.einsum("ic,kjc->kij", A1, A2r)))
    tot = chamfer(ct) + chamfer(cj)
    k = int(tot.argmin())
    return float(tot[k]), int(np.rad2deg(ANG[k]))


def work(h):
    try:
        return h["id"], descriptor(str(R / h["spec"]) if not h["spec"].startswith("/") else h["spec"])
    except Exception as ex:  # noqa: BLE001
        return h["id"], repr(ex)


def main():
    man = json.load(open(RUN / f"gen_{GEN:04d}/manifest.json"))["hands"]
    lab = json.load(open(RUN / f"gen_{GEN:04d}/labels.json"))
    man = [h for h in man if h["id"] in lab]
    Hd = {k: descriptor(v) for k, v in HUMAN.items()}
    with Pool(8) as p:
        D = dict(p.map(work, man, chunksize=32))
    bad = [k for k, v in D.items() if isinstance(v, str)]
    print("failed", len(bad), bad[:3], D[bad[0]] if bad else "")
    spec = {h["id"]: h["spec"] for h in man}; cell = {h["id"]: h["cell"] for h in man}
    res = {"between_humans": {a: {b: round(dist(Hd[a], Hd[b])[0], 4) for b in Hd} for a in Hd}, "nearest": {}}
    for k, hd in Hd.items():
        rows = sorted(((*dist(hd, d), i) for i, d in D.items() if not isinstance(d, str) and len(d[2]) == len(hd[2])))
        res["nearest"][k] = [{"id": i, "dist": round(s, 4), "rot_deg": a, "goals": lab[i][0], "cell": cell[i], "spec": spec[i]} for s, a, i in rows[:50]]
        res.setdefault("dist_quantiles", {})[k] = [round(float(np.quantile([r[0] for r in rows], q)), 4) for q in (0, 0.01, 0.1, 0.5, 0.9)]
        print(k, "quantiles", res["dist_quantiles"][k])
        for r in res["nearest"][k][:6]:
            print("  ", r["dist"], r["rot_deg"], round(r["goals"], 1), r["cell"], r["id"])
    print("between humans", res["between_humans"])
    OUT.write_text(json.dumps(res, indent=1)); print("->", OUT)


if __name__ == "__main__":
    main()
