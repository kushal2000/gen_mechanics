"""Draft niche categories (30 Nov 2026), each with one anthropomorphic option, measured on commercial hands (URDF) and v14
designs (design dict). Layout from in-palm finger directions, clustered by single linkage at <= 15 deg."""
import json, sys, collections
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R))
from hand_sampler.grammar import v3
v3.configure("v10")


def layout(dirs):
    n = len(dirs); a = np.sort(np.mod(dirs, 360)); d = np.diff(np.concatenate([a, a[:1] + 360]))
    if n == 1: return "single"
    cuts = np.where(d > 15)[0]
    if len(cuts) == 0: return "parallel"                                   # one cluster: all fingers point together
    k = len(cuts)                                                          # number of clusters on the circle
    if k == 1: return "parallel"
    sizes = sorted([(cuts[(i + 1) % k] - cuts[i]) % n or n for i in range(k)], reverse=True)
    if k == 2:
        if n == 2: return "opposed" if max(d) <= 240 else "thumb+group"  # pair: >= 120 deg apart = opposed, else angled
        return "thumb+group" if sizes[1] == 1 else "opposed"
    return "fan/radial"


def joint_plan(kinds_per_finger):
    k = [x for f in kinds_per_finger for x in f]; n = len(kinds_per_finger)
    if len(k) / n <= 2.5: return "sparse"
    if any(x in ("S", "R") for x in k): return "non-planar"
    return "abd+flex"                                                      # anthropomorphic: base abduction + flexion chain


def size(reach): return "small" if reach < 120 else ("human" if reach <= 190 else "large")


def uniform(lens, layout_):
    L = sorted(lens)[1:] if layout_ == "thumb+group" else sorted(lens)     # ignore the thumb when there is one
    return "uniform" if len(L) < 2 or min(L) / max(L) >= 0.8 else "mixed"


if __name__ == "__main__":
    from coevolution.evolution.descriptors_v3 import _frames, joint_kinds
    from hand_sampler.design_space import joint_axes_and_link_vectors
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    rows = []
    for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa"):
        ref = f"{h}_left_uniform_handonly_" + ("canonmount" if h in ("shadow", "sharpa") else "canoncmount")
        s = get_robot_spec(ref); pose, child_of = _frames(s)
        kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; n_ax, w_ax, l_ax = (e / np.linalg.norm(e, axis=1)[:, None])
        c = np.asarray(s.palm_center_offset); axl, _ = joint_axes_and_link_vectors(s.urdf_path, s.hand_joint_names, s.fingertip_body_names, s.fingertip_offsets)
        dirs, lens, kinds, reach = [], [], [], 0
        for fi, (joints, tip) in enumerate(zip(finger_layout(s).fingers, s.fingertip_body_names)):
            Mt = pose(tip); pad = Mt[:3, :3] @ np.asarray(s.fingertip_offsets[fi]) + Mt[:3, 3]
            base = pose(child_of[s.hand_joint_names[joints[0]]])[:3, 3]; d = pad - base
            dirs.append(np.degrees(np.arctan2(d @ w_ax, d @ l_ax))); lens.append(np.linalg.norm(d)); reach = max(reach, np.linalg.norm(pad - c) * 1000)
            kinds.append(joint_kinds(s, pose, child_of, axl, joints, d))
        lay = layout(dirs)
        rows.append((h, len(dirs), lay, joint_plan(kinds), size(reach), uniform(lens, lay), [round(x) for x in dirs]))
    print("COMMERCIAL"); [print("  ", r) for r in rows]
    RUN = R / "debug_outputs/coevolve/v14/k5_allf"; reg = json.load(open(RUN / "designs.json"))
    K = {"flex": "F", "abd": "A", "skew": "S", "roll": "R"}
    for g in (0, 10):
        ids = [x["id"] for x in json.load(open(RUN / f"gen_{g:04d}/manifest.json"))["hands"]]
        lab = json.load(open(RUN / f"gen_{g:04d}/labels.json"))
        cnt = collections.defaultdict(list)
        for i in ids:
            h = v3.hand_from_dict(reg[i]["design"]); c = v3.palm_centre_mm(h)
            lens = [np.linalg.norm(v3.fingertip_mm(f, c) - v3.finger_base_mm(f, c)) if hasattr(v3, "finger_base_mm") else 1 for f in h.fingers]
            lay = layout([f.facing for f in h.fingers])
            key = (lay, joint_plan([[K.get(v3.kind_of(f, jt), "F") for jt in f.joints] for f in h.fingers]), size(v3.design_reach_mm(h)))
            cnt[key].append(lab.get(i, [np.nan])[0])
        print(f"\nv14 gen {g} trained designs ({len(ids)}): by layout / joints / size")
        for dim, name in ((0, "layout"), (1, "joints"), (2, "size")):
            agg = collections.defaultdict(list)
            for k, v in cnt.items(): agg[k[dim]] += v
            print(f"  {name:7s}: " + ", ".join(f"{k} {len(v) / len(ids):.0%} (own {np.nanmean(v):.2f})" for k, v in sorted(agg.items())))
        anth = cnt.get(("thumb+group", "abd+flex", "human"), [])
        print(f"  all-anthropomorphic cell (thumb+group, abd+flex, human size): {len(anth)} designs, own {np.nanmean(anth) if anth else float('nan'):.2f}")
