"""Closest evolved design to each of LEAP, Allegro, Wuji, SHARPA (2 Dec 2026, v2 after the user: v1's in-plane rotation
let fan-shaped designs "match").

Per finger, in the palm frame (calibrated vendor mounts share the grammar's frame, so NO rotation): base = origin of the
finger's first actuated joint, tip = fingertip point, both divided by the hand's mean fingertip distance from the palm
centre (shape, not size), plus the finger's joint count. Fingers paired one-to-one (Hungarian), same finger count only.
cost(f, f') = |base - base'| + |tip - tip'| + 0.1 |joints - joints'|;  distance = mean over fingers.
Population: every trained design of v15/evo_xsec gens 0-16 (48k unique). Descriptors cached.
    .venv_isaacsim/bin/python experiments/02dec_sharpa_kin/human_match_v2.py
"""
import glob, json, pickle, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
RUN = R / "debug_outputs/coevolve/v15/evo_xsec"
HUMAN = {"LEAP": "leap_left_uniform_handonly_canoncmount_abd30", "Allegro": "allegro_left_uniform_handonly_canoncmount",
         "Wuji": "wuji2_left_uniform_handonly_canoncmount", "SHARPA": "sharpa_left_uniform_handonly_canonmount"}
OUT = Path(__file__).with_name("human_match_v2.json"); CACHE = R / "debug_outputs/calibration_audit/finger_desc_v15.pkl"


def descriptor(ref):
    import yourdfpy
    from isaacsimenvs.common.robots import get_robot_spec
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]
    B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    pf = lambda x: (np.asarray(x) - c) @ B.T                      # noqa: E731
    act = set(s.hand_joint_names); parent = {J.child: J for J in r.joint_map.values()}
    F = []
    for b, o in zip(s.fingertip_body_names, s.fingertip_offsets):
        chain, link = [], b
        while link in parent:
            J = parent[link]
            if J.name in act:
                chain.append(J)
            link = J.parent
        base = pf(r.get_transform(chain[-1].child, r.base_link)[:3, 3]) if chain else pf(r.get_transform(b, r.base_link)[:3, 3])
        tip = pf((r.get_transform(b, r.base_link) @ np.r_[o, 1.0])[:3])
        F.append((base, tip, len(chain)))
    sc = np.mean([np.linalg.norm(t) for _, t, _ in F])
    return np.array([b for b, _, _ in F]) / sc, np.array([t for _, t, _ in F]) / sc, np.array([n for _, _, n in F], float)


def dist(h, d):
    (B1, T1, N1), (B2, T2, N2) = h, d
    C = (np.linalg.norm(B1[:, None] - B2[None], axis=-1) + np.linalg.norm(T1[:, None] - T2[None], axis=-1)
         + 0.1 * np.abs(N1[:, None] - N2[None]))
    i, j = linear_sum_assignment(C)
    return float(C[i, j].mean())


def work(item):
    i, spec = item
    try:
        return i, descriptor(str(R / spec))
    except Exception as ex:  # noqa: BLE001
        return i, repr(ex)


def main():
    lab, spec = {}, {}
    for f in sorted(glob.glob(str(RUN / "gen_*/labels.json"))):
        g = Path(f).parent
        L = json.load(open(f)); M = {h["id"]: h for h in json.load(open(g / "manifest.json"))["hands"]}
        for i, v in L.items():
            lab[i] = v[0]; spec[i] = (M[i]["spec"], M[i]["cell"])    # latest gen's label wins
    D = pickle.load(open(CACHE, "rb")) if CACHE.exists() else {}
    todo = [(i, s) for i, (s, _) in spec.items() if i not in D]
    if todo:
        with Pool(12) as p:
            D.update(p.map(work, todo, chunksize=64))
        pickle.dump(D, open(CACHE, "wb"))
    print("designs", len(D), "failed", sum(isinstance(v, str) for v in D.values()))
    Hd = {k: descriptor(v) for k, v in HUMAN.items()}
    res = {"between_humans": {a: {b: round(dist(Hd[a], Hd[b]), 4) for b in Hd if len(Hd[b][0]) == len(Hd[a][0])} for a in Hd},
           "nearest": {}}
    for k, hd in Hd.items():
        rows = sorted((dist(hd, d), i) for i, d in D.items() if not isinstance(d, str) and len(d[0]) == len(hd[0]))
        res["nearest"][k] = [{"id": i, "dist": round(s, 4), "goals": lab[i], "cell": spec[i][1], "spec": spec[i][0], "rot_deg": 0}
                             for s, i in rows[:30]]
        q = [round(float(np.quantile([r[0] for r in rows], x)), 3) for x in (0, 0.01, 0.5)]
        print(k, "n", len(rows), "quantiles", q)
        for r in res["nearest"][k][:5]:
            print("  ", r["dist"], round(r["goals"], 1), r["cell"], r["id"])
    print(res["between_humans"])
    OUT.write_text(json.dumps(res, indent=1)); print("->", OUT)


if __name__ == "__main__":
    main()
