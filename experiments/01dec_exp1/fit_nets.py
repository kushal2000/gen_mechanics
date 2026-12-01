"""Fit HoD gen G's design value net on a GPU exactly as coevolve_v15e.search does (goals labels, seed cfg seed + G)."""
import json, sys
from pathlib import Path
import torch
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "experiments/30nov_v15_evo")]
import coevolve_v15e as cv  # noqa: E402
import design_value_net as dvn  # noqa: E402
G = int(sys.argv[1]); H = REPO / "debug_outputs/coevolve/v15/noevo_xsec"
reg = json.loads((H / "designs.json").read_text()); gd = H / f"gen_{G:04d}"
man = json.loads((gd / "manifest.json").read_text()); lab = json.loads((gd / "labels.json").read_text())
ids = [h["id"] for h in man["hands"] if h["id"] in lab]
net = dvn.fit_transformer([reg[i]["design"] for i in ids], [lab[i][0] for i in ids], seed=0 + G)
out = REPO / f"debug_outputs/coevolve/v15/exp1_hod_search/g{G}"; out.mkdir(parents=True, exist_ok=True)
torch.save({k: v.cpu() for k, v in net.net.state_dict().items()}, out / "value_net_fit.pt"); print("fit", G, len(ids))
