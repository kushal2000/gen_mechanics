"""A policy checkpoint with a FRESH critic, for continuing on a new task or hand set (generalises
experiments/30nov_wuji/fresh_critic.py, 30 Nov 2026; 17 Dec 2026 for coevolution/coevolve/driver.py init --init-from).

The actor (trunk, action heads, log-stds, input normaliser) is kept. The critic is reset:
  * the shared value head (a2c_network.value_head.*): re-initialised with nn.Linear's own init;
  * the value normaliser (value_mean_std): mean 0, var 1, count ~0;
  * an asymmetric critic (assymetric_vf_nets, central_val_stats), if the checkpoint has one: dropped, so a run with a
    central_value_config starts its critic from scratch (torch_runner's weights mode skips a missing one).
Why (memory finetune-new-hand-reset-critic, 7 Nov): weights-mode loading copies the critic and its cumulative value
normaliser (count ~1e10, frozen at the old run's return scale); on a new task the advantages are garbage.

    python -m coevolution.coevolve.fresh_critic <in.pth> <out.pth>
"""
import sys

import torch


def fresh_critic(src: str, dst: str, seed: int = 0) -> list[str]:
    ck = torch.load(src, map_location="cpu", weights_only=False)
    st = ck[0] if 0 in ck else ck
    sd = st["model"]
    torch.manual_seed(seed)
    reset = []
    for k in [k for k in sd if k.startswith("a2c_network.value_head.") and k.endswith(".weight")]:
        out_f, in_f = sd[k].shape
        lin = torch.nn.Linear(in_f, out_f)
        sd[k] = lin.weight.data.to(sd[k].dtype)
        sd[k.replace(".weight", ".bias")] = lin.bias.data.to(sd[k].dtype)
        reset.append(k)
    if "value_mean_std.running_mean" in sd:
        sd["value_mean_std.running_mean"].zero_()
        sd["value_mean_std.running_var"].fill_(1.0)
        sd["value_mean_std.count"].fill_(1e-4)
        reset.append("value_mean_std")
    for k in ("assymetric_vf_nets", "central_val_stats"):
        if k in st:
            del st[k]
            reset.append(k)
    torch.save(ck, dst)
    return reset


if __name__ == "__main__":
    print("fresh critic:", fresh_critic(sys.argv[1], sys.argv[2]), "->", sys.argv[2])
