"""Exp 1 (1 Dec 2026): House-of-Dextra design search. For HoD (v15/noevo_xsec) generation G: fit the design value net on
that generation's training labels (goals/ep, its frozen policy), run 5 rounds of MAP-Elites FROM SCRATCH on the v15 seed
archive with our operators and v15e's search settings (coevolve_v15e.search, label goals), then write the top 10 of the
final archive by predicted fitness (and the top 10 trained designs by label, as a reference) to top10.json + manifests.
    python experiments/01dec_exp1/hod_search.py --gen G --workers 32
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "experiments/30nov_v15_evo")]
import coevolve_v15e as cv  # noqa: E402
import design_value_net as dvn  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int, required=True); ap.add_argument("--workers", type=int, default=32)
a = ap.parse_args()
HOD = REPO / "debug_outputs/coevolve/v15/noevo_xsec"
out = REPO / f"debug_outputs/coevolve/v15/exp1_hod_search/g{a.gen}"; out.mkdir(parents=True, exist_ok=True)
cfg = {**json.loads((REPO / "debug_outputs/coevolve/v15/evo_xsec/config.json").read_text()), "workers": a.workers}
reg = json.loads((HOD / "designs.json").read_text())
archive = json.loads((HOD / "gen_0000/archive.json").read_text())          # the seed archive: search from scratch
gd = HOD / f"gen_{a.gen:04d}"
man = json.loads((gd / "manifest.json").read_text()); lab = json.loads((gd / "labels.json").read_text())
cap = {}
orig = dvn.fit_transformer
FIT = out / "value_net_fit.pt"          # fitted on a GPU by fit_nets.py (CPU fitting is ~20x slower)


def _fit(ds, ys, seed=0, **k):
    import torch
    if not FIT.exists():
        return cap.setdefault("net", orig(ds, ys, seed=seed, **k))
    net = dvn._net(dropout=0.3); net.load_state_dict(torch.load(FIT, map_location="cpu")); net.eval()
    def predict(dd):
        out_ = []
        with torch.no_grad():
            for j in range(0, len(dd), 2048):
                out_.append(net(*dvn.batch(dd[j:j + 2048])).numpy())
        return np.concatenate(out_) if out_ else np.zeros(0)
    predict.net = net
    return cap.setdefault("net", predict)


dvn.fit_transformer = _fit
nd = out / "final"; nd.mkdir(exist_ok=True); cv.gen_dir(out, a.gen).mkdir(parents=True, exist_ok=True)
res = cv.search(out, cfg, reg, man, archive, lab, a.gen, nd)
net = cap["net"]
final = [i for v in json.loads((nd / "archive.json").read_text()).values() for i in v]
reg = json.loads((out / "designs.json").read_text())
pred = net([reg[i]["design"] for i in final])
TOPK = int(os.environ.get("TOPK", "100"))       # 2 Dec (the user): evaluate the top 100, not 10
order = np.argsort(-pred)[:TOPK]
top = [{"id": final[j], "spec": reg[final[j]]["spec"], "cell": reg[final[j]]["niche"], "pred": float(pred[j]),
        "label": lab.get(final[j], [None])[0], "born": reg[final[j]]["born"]} for j in order]
tr = sorted(lab, key=lambda i: -lab[i][0])[:10]
ptr = net([reg[i]["design"] for i in tr])
ref = [{"id": i, "spec": reg[i]["spec"], "cell": reg[i]["niche"], "pred": float(p), "label": lab[i][0]} for i, p in zip(tr, ptr)]
json.dump({"gen": a.gen, "search": res, "top10": top, "trained_top10": ref}, open(out / "top10.json", "w"), indent=1)
grid = man["grid"]
rows, seen = [], set()
for tag, rs in (("search", top), ("trained", ref)):
    for r in rs:
        if r["id"] not in seen:
            seen.add(r["id"]); rows.append({"id": r["id"], "spec": r["spec"], "niche": "eval", "cell": r["cell"], "pred": r["pred"], "label": r["label"]})
json.dump({"generation": a.gen, "grid": grid, "hands": rows}, open(out / "eval_manifest.json", "w"))
cv.precompute_xsec(out / "eval_manifest.json", a.workers)
print("[hod_search] gen", a.gen, "top10 pred", [round(r["pred"], 3) for r in top], "trained top10 label", [round(r["label"], 3) for r in ref], flush=True)
