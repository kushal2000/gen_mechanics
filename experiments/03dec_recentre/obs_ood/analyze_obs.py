"""Compare the observation numbers the v16 gen 18 policy sees on vendor hands vs grammar hands (collect_obs.py output).
Static (q = 0 reset): each enabled joint's token [origin (3), axis (3), link vector (3)] in the palm frame, plus palm
extents; how far is each vendor joint token from the nearest grammar joint token, vs a grammar hand's own tokens from
the other grammar hands (leave-one-hand-out)? Dynamic (rollout): per field, the share of vendor values outside the
grammar's 1-99% range. -> printed tables + debug_outputs/recentre_03dec/obs_ood/summary.json"""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; O = R / "debug_outputs/recentre_03dec/obs_ood"
d = np.load(O / (sys.argv[1] if len(sys.argv) > 1 else "obs.npz"), allow_pickle=True)
sizes = json.loads(str(d["sizes"])); obs_list = list(d["obs_list"]); hands = list(d["hands"]); G = int(d["n_grammar"])
hand_of = d["hand_of"]; en = d["joint_enabled"] > 0.5; nh = en.shape[1]
off, sl = 0, {}
for f in obs_list: sl[f] = slice(off, off + sizes[f]); off += sizes[f]
def field(X, f): return X[..., sl[f]].astype(np.float64)
name = lambda i: Path(hands[i]).name.split("_")[0] if i >= G else f"g{i}"
S = d["static"]; Dy = d["dyn"].reshape(-1, d["dyn"].shape[-1]); hod = np.tile(hand_of, d["dyn"].shape[0])
# --- static joint tokens --------------------------------------------------------------------------------------------
tok = np.concatenate([field(S, f).reshape(len(S), nh, 3) for f in ("joint_origin", "joint_axis", "joint_link_vec")], -1)
first = {h: np.where(hand_of == h)[0][0] for h in range(len(hands))}
T = {h: tok[first[h]][en[first[h]]] for h in range(len(hands))}             # (n_joints_h, 9), one env per hand
gram = np.concatenate([T[h] for h in range(G)]); sd = gram.std(0) + 1e-9
def nn(A, B): return np.sqrt((((A[:, None] - B[None]) / sd) ** 2).sum(-1)).min(1)
loo = np.concatenate([nn(T[h], np.concatenate([T[k] for k in range(G) if k != h])) for h in range(G)])
print(f"static joint tokens [origin, axis, link vec] (palm frame), NN distance to the grammar pool in grammar-std units")
print(f"  grammar hands (leave-one-out): median {np.median(loo):.2f}, p90 {np.percentile(loo, 90):.2f}")
summ = {"loo_median": float(np.median(loo)), "loo_p90": float(np.percentile(loo, 90)), "hands": {}}
for h in range(G, len(hands)):
    dd = nn(T[h], gram); pct = (loo[None] < dd[:, None]).mean(1) * 100
    # which component is the most off: per-dim distance to the NN token
    B = gram[np.sqrt((((T[h][:, None] - gram[None]) / sd) ** 2).sum(-1)).argmin(1)]
    per = np.abs(T[h] - B) / sd; grp = {"origin": per[:, :3].sum(1).mean(), "axis": per[:, 3:6].sum(1).mean(), "link": per[:, 6:].sum(1).mean()}
    summ["hands"][name(h)] = {"nn_median": float(np.median(dd)), "nn_p90": float(np.percentile(dd, 90)), "share_beyond_grammar_p90": float((dd > np.percentile(loo, 90)).mean()), **{k: float(v) for k, v in grp.items()}}
    print(f"  {name(h):8s} median {np.median(dd):.2f} p90 {np.percentile(dd, 90):.2f}  joints beyond grammar p90: {(dd > np.percentile(loo, 90)).mean():4.0%}   off by: origin {grp['origin']:.2f} axis {grp['axis']:.2f} link {grp['link']:.2f}")
pe = field(S, "palm_extents"); gpe = np.array([pe[first[h]] for h in range(G)]) * 1000
print(f"palm_extents mm: grammar n/w/l median {np.median(gpe, 0).round(0)} range w {gpe[:,1].min():.0f}-{gpe[:,1].max():.0f} l {gpe[:,2].min():.0f}-{gpe[:,2].max():.0f}")
print("  " + "  ".join(f"{name(h)} {(pe[first[h]]*1000).round(0)[1:]}" for h in range(G, len(hands))))
# --- dynamic fields ---------------------------------------------------------------------------------------------------
print("\ndynamic (rollout) fields: share of vendor values outside the grammar's 1-99% range (per dim; joint fields over enabled slots)")
fields = [f for f in ("joint_pos", "joint_vel", "prev_action_targets", "joint_origin", "joint_axis", "joint_link_vec", "keypoints_rel_ee", "keypoints_rel_goal", "object_vel") if f in sl]
nj = sizes["joint_pos"]; hand_cols = np.arange(nj - nh, nj)                   # hand slots are the last nh joints
enD = en[hod]
def vals(f, mask):
    X = field(Dy[mask], f)
    if f in ("joint_pos", "joint_vel", "prev_action_targets"):
        X = X[:, hand_cols]; return [X[:, j][enD[mask][:, j]] for j in range(nh)]
    if X.shape[1] == 3 * nh:
        X = X.reshape(len(X), nh, 3); return [X[:, j, c][enD[mask][:, j]] for j in range(nh) for c in range(3)]
    return [X[:, c] for c in range(X.shape[1])]
gm = hod < G; ref = {f: vals(f, gm) for f in fields}
print(f"{'hand':8s} " + " ".join(f"{f[:14]:>14s}" for f in fields))
for h in range(G - 0, len(hands)):
    m = hod == h; row = []
    for f in fields:
        out, tot = 0, 0
        for gv, vv in zip(ref[f], vals(f, m)):
            if len(gv) < 50 or len(vv) == 0: continue
            lo, hi = np.percentile(gv, [1, 99]); out += ((vv < lo) | (vv > hi)).sum(); tot += len(vv)
        row.append(out / max(tot, 1)); summ["hands"][name(h)][f"out_{f}"] = row[-1]
    print(f"{name(h):8s} " + " ".join(f"{v:14.0%}" for v in row))
gsh = []
for h in range(G):                                                          # grammar hands vs the rest: the baseline
    m = hod == h; r = []
    for f in fields[:3]:
        out, tot = 0, 0
        for gv, vv in zip(vals(f, gm & (hod != h)), vals(f, m)):
            if len(gv) < 50 or len(vv) == 0: continue
            lo, hi = np.percentile(gv, [1, 99]); out += ((vv < lo) | (vv > hi)).sum(); tot += len(vv)
        r.append(out / max(tot, 1))
    gsh.append(r)
print("grammar hand (median over hands, vs the other grammar hands): " + " ".join(f"{f}:{v:.0%}" for f, v in zip(fields[:3], np.median(gsh, 0))) + "  (2% expected)")
(O / "summary.json").write_text(json.dumps(summ, indent=1))
