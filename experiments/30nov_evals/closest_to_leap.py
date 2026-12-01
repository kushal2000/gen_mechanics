"""Exp 4 / Result 2 (1 Dec 2026): v14 designs nearest to LEAP's v10 grammar replica by a finger-matched kinematic distance.
Pool: v14/k5_allf designs trained in gens 14-19 with own goals/ep >= 20 (latest label). Per hand, each finger: base point
in the palm plane relative to the palm centre (per 100 mm), direction (unit, palm frame), joint-kind sequence, link lengths.
Finger cost = |base diff| + 4 (1 - cos dir) + 0.25 x kind-sequence mismatches (per slot, length difference counted) +
0.5 |total length diff| / 100 mm; Hungarian matching; 6.0 per unmatched finger; the min over mirror and in-plane rotation\n(15 deg steps: layout, not heading; a first pass without rotation and with 3.0 per finger picked 2-up-2-right hands); + |spread diff| / 90 deg + |thumb opposition
diff| / 90 deg; the min over the design and its mirror (thumb side). Writes reports/closest_to_leap.json + a contact sheet.
    .venv_isaacsim/bin/python experiments/30nov_evals/closest_to_leap.py
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from hand_sampler.grammar import v3  # noqa: E402
v3.configure("v10")
RUN = R / "debug_outputs/coevolve/v14/k5_allf"
LEAP = R / "debug_outputs/coevolve/v14/commercial_snapped/leap_v10/leap_v10.spec.json"


def feats(hand, mirror=False):
    c = v3.palm_centre_mm(hand); out = []
    for f in hand.fingers:
        B = v3.finger_frame(f); d = np.asarray(B[:, 0], float).copy(); p = np.array([f.y - c[0], f.z - c[1]], float) / 100
        if mirror:
            d[1] *= -1; p[0] *= -1
        out.append({"p": p, "d": d / np.linalg.norm(d), "k": [v3.kind_of(f, j) for j in f.joints],
                    "L": sum(j.length for j in f.joints) / 100})
    return out


def inplane(d):
    return np.degrees(np.arctan2(d[2], d[1]))


def spread(F):
    a = np.sort([inplane(f["d"]) % 360 for f in F]); gaps = np.diff(np.r_[a, a[0] + 360])
    return 360 - gaps.max()


def opposition(F):
    """the largest angle between a finger's direction and the mean of the others (the most opposed digit)"""
    best = 0.0
    for i, f in enumerate(F):
        m = np.mean([g["d"] for j, g in enumerate(F) if j != i], 0)
        if np.linalg.norm(m) > 1e-6:
            best = max(best, np.degrees(np.arccos(np.clip(f["d"] @ m / np.linalg.norm(m), -1, 1))))
    return best


def fcost(a, b):
    ka, kb = a["k"], b["k"]
    mis = sum(x != y for x, y in zip(ka, kb)) + abs(len(ka) - len(kb))
    return np.linalg.norm(a["p"] - b["p"]) + 4.0 * (1 - a["d"] @ b["d"]) + 0.25 * mis + 0.5 * abs(a["L"] - b["L"])


def rotate(F, deg):
    t = np.radians(deg); Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return [{**f, "p": Rm @ f["p"], "d": np.r_[f["d"][0], Rm @ f["d"][1:]]} for f in F]


def dist(FL, hand):
    """min over mirror and in-plane rotation (15 deg steps): the layout, not its absolute heading, is compared"""
    best = None
    extra = 6.0 * abs(len(hand.fingers) - len(FL))
    for mir in (False, True):
        F0 = feats(hand, mir)
        for deg in range(0, 360, 15):
            F = rotate(F0, deg)
            C = np.array([[fcost(a, b) for b in F] for a in FL]); r, c = linear_sum_assignment(C)
            d = C[r, c].sum() + extra + abs(spread(F) - spread(FL)) / 90 + abs(opposition(F) - opposition(FL)) / 90
            best = d if best is None else min(best, d)
    return float(best)


def main():
    reg = json.loads((RUN / "designs.json").read_text()); lab = {}
    for g in range(14, 20):
        for i, v in json.loads((RUN / f"gen_{g:04d}/labels.json").read_text()).items():
            lab[i] = v[0]
    pool = [i for i, v in lab.items() if v >= 20]
    if len(pool) < 30:
        pool = [i for i, v in lab.items() if v >= 10]
    leap = v3.hand_from_dict(json.loads(LEAP.read_text())["design"]); FL = feats(leap)
    print("LEAP fingers", len(FL), "kinds", [f["k"] for f in FL], "spread", round(spread(FL)), "opp", round(opposition(FL)))
    D = sorted(((dist(FL, v3.hand_from_dict(reg[i]["design"])), i) for i in pool))
    res = [{"id": i, "dist": round(d, 3), "goals": round(lab[i], 2), "fingers": len(reg[i]["design"]["fingers"]) if isinstance(reg[i]["design"], dict) else None,
            "spec": reg[i]["spec"]} for d, i in D[:20]]
    print("pool", len(pool)); [print(r) for r in res[:8]]
    (R / "debug_outputs/coevolve/reports/closest_to_leap.json").write_text(json.dumps({"pool": len(pool), "top": res}, indent=1))
    # contact sheet: LEAP + the 6 closest, top-down, one scale
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(R / "experiments/30nov_evals"))
    import fig_designs_vs_leap as fd
    import matplotlib.pyplot as plt
    hands = [leap] + [v3.hand_from_dict(reg[r["id"]]["design"]) for r in res[:6]]
    S = [fd.solids(h) for h in hands]
    half = max(float((np.concatenate([P for P, *_ in s_]).ptp(0)[1:]).max()) for s_ in S) / 2 * 1.04
    fig = plt.figure(figsize=(14, 2.8))
    for k in range(7):
        ax = fig.add_subplot(1, 7, k + 1, projection="3d"); fd.draw_top(ax, S[k], half)
        ax.set_title("LEAP (replica)" if k == 0 else f"#{k} {res[k-1]['id']}\nd={res[k-1]['dist']:.2f}, {res[k-1]['goals']:.1f} goals/ep", fontsize=8)
    fig.savefig(R / "debug_outputs/coevolve/reports/closest_to_leap_candidates.png", dpi=130, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
