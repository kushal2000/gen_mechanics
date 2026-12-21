"""A v16 joint-transformer checkpoint without object_vel in the actor's input (17 Dec 2026, the warm-start quick test):
the six global columns object_vel fed (v16 obs_list: 30 arm columns, keypoints_rel_ee 12, keypoints_rel_goal 12,
object_vel 6 -> global columns 54..59 of 71) are cut from global_norm's statistics and from every Linear that reads the
raw global vector (global_proj, arm_head.0, value_head.0, and any other with that input width), so the network computes
what it did with object_vel's normalised input at 0, i.e. object_vel at its running mean. Everything else is unchanged.

    .venv_isaacsim/bin/python experiments/17dec_simtoolreal_dr/drop_object_vel.py <in.pth> <out.pth>
"""
import sys

import torch

LO, HI, GLOBAL_DIM = 54, 60, 71
src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
st = ck[0] if 0 in ck else ck
sd = st["model"]
assert sd["a2c_network.global_norm.running_mean"].shape == (GLOBAL_DIM,), "not a v16 obs layout"
G = sd["a2c_network.global_proj.weight"].shape[1]
d = sd["a2c_network.global_proj.weight"].shape[0]
keep_g = [i for i in range(GLOBAL_DIM) if not LO <= i < HI]
cut = []
for k in list(sd):
    v = sd[k]
    if k in ("a2c_network.global_norm.running_mean", "a2c_network.global_norm.running_var"):
        sd[k] = v[keep_g].clone(); cut.append(k)
    elif v.ndim == 2 and k.startswith("a2c_network.") and v.shape[1] in (G, d + G, 2 * d + G):
        base = v.shape[1] - G
        keep = [i for i in range(v.shape[1]) if not base + LO <= i < base + HI]
        sd[k] = v[:, keep].clone(); cut.append(f"{k} {tuple(v.shape)} -> {tuple(sd[k].shape)}")
for k in ("optimizer", "obs", "env_state"):
    st.pop(k, None)
torch.save(ck, dst)
print("object_vel cut from:", *cut, sep="\n  ")
