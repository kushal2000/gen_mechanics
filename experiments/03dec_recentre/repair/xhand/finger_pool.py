"""XHand repair (4 Dec 2026): why does XHand transfer to v16:18 (1.74) but not v15:19 (0.36)? The policies use PER-FINGER
tokens (coevolution/networks/joint_transformer.py, token_mode finger: a finger's joint tokens palm -> tip side by side,
absent slots zero, + slot-validity bits). Builds the finger-token pools of 300 training hands per run (static q = 0
tokens, repair/leap/tok.py frame) and reports, per vendor finger: the share of training fingers with the same joint count
and the same axis-kind sequence (A = axis along n, F = otherwise), and the NN distance of the finger token (v16-pool sd
units, ghost slots zero). Also per joint: share of training joints within 1.5 sd (as repair/allegro/density.py).
    .venv_isaacsim/bin/python finger_pool.py [spec.json ...]"""
import collections, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leap")); from tok import tokens, R  # noqa: E402
O = R / "debug_outputs/recentre_03dec/repair/xhand"; NS = 5
MAN = {"v15": "debug_outputs/coevolve/v15/evo_xsec/gen_0019/manifest.json", "v16": "debug_outputs/coevolve/v16/evo_shell_motor/gen_0018/manifest.json"}


def fingers_of(spec):
    """[(finger name, [joint idx palm -> tip])] from the URDF chain (joint order in the spec is palm -> tip per finger)."""
    import yourdfpy
    s = json.loads(Path(spec).read_text()); r = yourdfpy.URDF.load(str(R / s["urdf"]), load_meshes=False, build_scene_graph=False)
    par = {j.child: j for j in r.robot.joints}; idx = {j: k for k, j in enumerate(s["hand_joint_names"])}; out = []
    for t in s["fingertip_body_names"]:
        ch, b = [], t
        while b in par:
            j = par[b]
            if j.name in idx: ch.append(idx[j.name])
            b = j.parent
        out.append((t, ch[::-1]))
    return out


def ftok(X, ks):
    v = np.zeros((NS, 9)); v[:len(ks)] = X[ks]; return v


def kinds(X, ks): return "".join("A" if abs(X[k][3]) > 0.7 else "F" for k in ks)


def pool(run, N=300):
    f = O / f"fpool_{run}.npz"
    if f.exists(): d = np.load(f); return d["tok"], list(d["seq"]), d["jt"]
    hs = random.Random(0).sample(json.loads((R / MAN[run]).read_text())["hands"], N); T, S, J = [], [], []
    for h in hs:
        X, _ = tokens(R / h["spec"]); J.append(X)
        for _, ks in fingers_of(R / h["spec"]): T.append(ftok(X, ks)); S.append(kinds(X, ks))
    T, J = np.array(T), np.concatenate(J); np.savez_compressed(f, tok=T, seq=np.array(S), jt=J); return T, S, J


if __name__ == "__main__":
    P = {k: pool(k) for k in ("v15", "v16")}
    sdj = P["v16"][2].std(0) + 1e-9; sdf = np.tile(sdj, NS)
    specs = sys.argv[1:] or [str(R / "debug_outputs/recentre_03dec/cal2/xhand_gkc2.spec.json"), str(R / "debug_outputs/recentre_03dec/cal2/wuji2_gkc2.spec.json")]
    for sp in specs:
        X, s = tokens(sp); print(f"== {Path(sp).name}")
        print(f"  {'finger':28s} {'seq':5s} | {'same n v15/v16':>15s} | {'same seq v15/v16':>16s} | {'finger-tok NN v15/v16':>21s}")
        for t, ks in fingers_of(sp):
            q, sq = ftok(X, ks).ravel(), kinds(X, ks); r = []
            for k in ("v15", "v16"):
                T, S, _ = P[k]; n = np.array([len(x) for x in S])
                d = np.sqrt((((T.reshape(len(T), -1) - q) / sdf) ** 2).sum(1))
                r.append((np.mean(n == len(ks)), np.mean(np.array(S) == sq), d.min(), np.mean(d < 3.0)))
            print(f"  {t:28s} {sq:5s} | {r[0][0]:6.3f} / {r[1][0]:6.3f} | {r[0][1]:7.3f} / {r[1][1]:6.3f} | {r[0][2]:6.2f} / {r[1][2]:5.2f} (<3: {r[0][3]:.3f}/{r[1][3]:.3f})")
        print(f"  per joint: share of training joints within 1.5 sd (per mille) v15 / v16")
        for j, n in enumerate(s["hand_joint_names"]):
            c = [np.mean(np.sqrt((((P[k][2] - X[j]) / sdj) ** 2).sum(1)) < 1.5) * 1000 for k in ("v15", "v16")]
            print(f"    {n[:30]:30s} {c[0]:6.1f} / {c[1]:6.1f}")
