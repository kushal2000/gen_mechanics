"""A policy checkpoint with a FRESH critic (30 Nov 2026), for fine-tuning on a new hand: the value head re-initialised
(nn.Linear's own init) and the value normaliser reset (mean 0, var 1, count ~0); actor, trunk and log-stds unchanged.
Why (memory: finetune-new-hand-reset-critic, 7 Nov): weights-mode loading copies the critic and its cumulative value
normaliser (count ~1e10, frozen at the old run's return scale); on a hand with different returns the advantages are
garbage and the fine-tune sat at 0 goals.

    .venv_isaacsim/bin/python experiments/30nov_wuji/fresh_critic.py <in.pth> <out.pth>
"""
import sys
import torch
src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
st = ck[0] if 0 in ck else ck
sd = st["model"]
torch.manual_seed(0)
for k in [k for k in sd if k.startswith("a2c_network.value_head.") and k.endswith(".weight")]:
    out_f, in_f = sd[k].shape
    lin = torch.nn.Linear(in_f, out_f)
    sd[k] = lin.weight.data.to(sd[k].dtype); sd[k.replace(".weight", ".bias")] = lin.bias.data.to(sd[k].dtype)
sd["value_mean_std.running_mean"].zero_(); sd["value_mean_std.running_var"].fill_(1.0); sd["value_mean_std.count"].fill_(1e-4)
torch.save(ck, dst)
print("fresh critic:", [k for k in sd if "value" in k], "->", dst)
