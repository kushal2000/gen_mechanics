"""Fig. 4 gap-filling (4 Dec 2026): write Exp-1-protocol eval manifests for the (method, generation) pairs that lack a
re-evaluation, plus tasks.txt (one line per eval job) for eval_array.sub. Same selection as
debug_outputs/coevolve/v15/exp1_evodex/run_evals_after_hod.sh:
  ours / greedy: the generation's top 100 trained designs by training label, that generation's shared policy;
  EvoDex: every trained design of the generation, each with its own MLP (--ensemble).
Outputs go under plot_figures/data/prior_works_comparison/_build/evals/<method>/. Existing evals (in debug_outputs or here)
are skipped. Greedy gen 0 is not queued: it is ours gen 0 (grafted: same designs, labels and policy).
    python plot_figures/data/prior_works_comparison/_build/make_eval_manifests.py
"""
import glob, json
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
V15 = REPO / "debug_outputs/coevolve/v15"; EVX = REPO / "debug_outputs/coevolve/evodex/latent_v15"
OUT = Path(__file__).resolve().parent / "evals"
rel = lambda p: str(Path(p).resolve().relative_to(REPO))
tasks = []


def shared(method, run, existing):
    o = OUT / method; o.mkdir(parents=True, exist_ok=True)
    st = json.loads((V15 / run / "state.json").read_text())
    for gd in sorted((V15 / run).glob("gen_*")):
        g = int(gd.name[4:])
        if not (gd / "labels.json").exists() or not (gd / "policy.pth").exists() or str(g) not in st["train_runs"]:
            continue
        if (existing and Path(existing.format(g=g)).exists()) or (o / f"top100_eval_g{g}.json").exists():
            continue
        if method == "greedy" and g == 0:
            continue
        lab = json.loads((gd / "labels.json").read_text()); man = json.loads((gd / "manifest.json").read_text())
        top = sorted((h for h in man["hands"] if h["id"] in lab), key=lambda h: -lab[h["id"]][0])[:100]
        mf = o / f"top100_g{g}_manifest.json"
        json.dump({"generation": g, "grid": man["grid"], "hands": [{"id": h["id"], "spec": h["spec"], "niche": "eval", "cell": h["cell"],
                   "label": lab[h["id"]][0]} for h in top]}, open(mf, "w"))
        tasks.append(f"{rel(mf)} {st['train_runs'][str(g)]} {rel(gd / 'policy.pth')} {rel(o / f'top100_eval_g{g}.json')}")


def evodex():
    o = OUT / "evodex"; o.mkdir(parents=True, exist_ok=True)
    tr0 = json.loads((V15 / "evo_xsec/state.json").read_text())["train_runs"]["0"]
    grid = json.loads((V15 / "exp1_evodex/all_g0_manifest.json").read_text())["grid"]
    for sf in sorted(EVX.glob("gen_*/summary.json")):
        g = int(sf.parent.name[4:])
        if (V15 / f"exp1_evodex/all_eval_g{g}.json").exists() or (o / f"all_eval_g{g}.json").exists():
            continue
        d = json.loads(sf.read_text())["designs"]
        rows = []
        for i, v in sorted(d.items(), key=lambda kv: -kv[1]["fitness"]):
            pol = glob.glob(str(sf.parent / f"p*/policies/{i}.pt")); assert len(pol) == 1, (i, pol)
            rows.append({"id": i, "spec": f"debug_outputs/coevolve/evodex/latent_v15/hands/{i}/{i}.spec.json", "niche": "eval", "cell": "",
                         "policy": rel(pol[0]), "fitness": v["fitness"], "label": v["goals"], "gen": g})
        mf = o / f"all_g{g}_manifest.json"
        json.dump({"generation": g, "grid": grid, "hands": rows}, open(mf, "w"))
        tasks.append(f"{rel(mf)} {tr0} ENSEMBLE {rel(o / f'all_eval_g{g}.json')}")


shared("ours", "evo_xsec", str(V15 / "exp1_ours/top100_eval_g{g}.json"))
shared("greedy", "noniche_greedy", None)
evodex()
(OUT / "tasks.txt").write_text("\n".join(tasks) + "\n")
print(len(tasks), "tasks ->", OUT / "tasks.txt")
