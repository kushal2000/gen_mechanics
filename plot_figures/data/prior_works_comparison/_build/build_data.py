"""Fig. 4 data (prior-works comparison, 4 Dec 2026): four design-search methods on the v15 design space and task
(pen reorientation, goals / episode, capped at 50), as long-format CSVs in plot_figures/data/prior_works_comparison/.

    .venv_isaacsim/bin/python plot_figures/data/prior_works_comparison/_build/build_data.py [--no-designs]

Re-run any time: it picks up every generation and every re-evaluation present (debug_outputs/coevolve/v15/exp1_* and
this folder's evals/, written by eval_array.sub). See ../README.md for sources and definitions. Reads only; writes only
under plot_figures/data/prior_works_comparison/.
"""
import csv, glob, gzip, json, shutil, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1]; BUILD = OUT / "_build"; EV = BUILD / "evals"
V15 = REPO / "debug_outputs/coevolve/v15"; EVX = REPO / "debug_outputs/coevolve/evodex/latent_v15"
STEP_B = 1.024              # env steps per generation (B) for the three shared-policy runs (1302 epochs x 49,152 envs x 16)
METHODS = [("ours", "CoEvolve (MAP-Elites, ours)"), ("greedy", "CoEvolve (greedy)"),
           ("hod", "House of Dextra"), ("evodex", "EvoDexBots")]
RUN = {"ours": "evo_xsec", "greedy": "noniche_greedy", "hod": "noevo_xsec"}
FEASIBLE = set(json.loads((V15 / "evo_feasible_cells.json").read_text())["cells"])     # the 1,071 v15-feasible of 1,512 cells


def fingers_of(cell):
    return int(cell.split("_")[0][1:]) if cell else -1


# ------------------------------------------------------------------ niche cells for EvoDex designs (cached)
def evodex_cells(ids):
    cache_f = BUILD / "evodex_cells.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    todo = [i for i in ids if i not in cache]
    if todo:
        sys.path[:0] = [str(REPO), str(REPO / "experiments/30nov_v15_seed")]
        from hand_sampler.grammar import v3        # read-only import
        v3.configure("v10")                         # the v15 grammar (as coevolve_v15e / evodex latent search)
        import niches_v15                           # read-only import: the v15 MAP-Elites cell of a design
        for i in todo:
            d = json.loads((EVX / f"hands/{i}/{i}.design.json").read_text())
            cache[i] = niches_v15.cell(v3.hand_from_dict(d))
        cache_f.write_text(json.dumps(cache, indent=0, sort_keys=True))
    return cache


# ------------------------------------------------------------------ training populations (every trained design)
def shared_population(m):
    """gen -> list of dicts(id, label, episodes, cell, spec) for every design trained in that generation."""
    out = {}
    for gd in sorted((V15 / RUN[m]).glob("gen_*")):
        if not (gd / "labels.json").exists():
            continue
        lab = json.loads((gd / "labels.json").read_text()); man = json.loads((gd / "manifest.json").read_text())["hands"]
        out[int(gd.name[4:])] = [dict(id=h["id"], label=lab[h["id"]][0], episodes=lab[h["id"]][1], cell=h["cell"], spec=h["spec"])
                                 for h in man if h["id"] in lab]
    return out


def evodex_population():
    out, steps = {}, {}
    for sf in sorted(EVX.glob("gen_*/summary.json")):
        g = int(sf.parent.name[4:]); s = json.loads(sf.read_text())
        out[g] = [dict(id=i, label=v["goals"], episodes=v["episodes"], fitness=v["fitness"],
                       spec=f"debug_outputs/coevolve/evodex/latent_v15/hands/{i}/{i}.spec.json") for i, v in s["designs"].items()]
        steps[g] = s["env_steps_total"]
    cells = evodex_cells([d["id"] for p in out.values() for d in p])
    for p in out.values():
        for d in p:
            d["cell"] = cells[d["id"]]
    return out, steps


# ------------------------------------------------------------------ re-evaluations (Exp 1 protocol, 100 episodes / design)
def reevals(m, pop):
    """gen -> {id: dict(goals, sem, cell, kind, src)}; kind = 'trained' or 'searched' (HoD search only)."""
    out = {}
    if m in ("ours", "greedy"):
        for g in pop:
            fs = ([V15 / f"exp1_ours/top100_eval_g{g}.json", EV / f"ours/top100_eval_g{g}.json"] if m == "ours" or g == 0 else
                  [EV / f"greedy/top100_eval_g{g}.json"])          # greedy gen 0 = ours gen 0 (grafted: same designs, labels, policy)
            f = next((f for f in fs if f.exists()), None)
            if f:
                out[g] = {i: dict(goals=r["goals_per_episode"], sem=r["sem"], cell=r["cell"], kind="trained", src=str(f.relative_to(REPO)))
                          for i, r in json.loads(f.read_text()).items()}
    elif m == "hod":
        for d in sorted(V15.glob("exp1_hod_search/g*/eval.json")):
            g = int(d.parent.name[1:]); t = json.loads((d.parent / "top10.json").read_text())
            tr = {r["id"] for r in t["trained_top10"]}; sr = {r["id"] for r in t["top10"]}
            out[g] = {i: dict(goals=r["goals_per_episode"], sem=r["sem"], cell=r["cell"], kind="searched" if i in sr else "trained",
                              src=str(d.relative_to(REPO))) for i, r in json.loads(d.read_text()).items()}
            assert all(i in tr or i in sr for i in out[g])
    else:
        cells = {d["id"]: d["cell"] for p in pop.values() for d in p}
        for g in pop:
            f = next((f for f in (V15 / f"exp1_evodex/all_eval_g{g}.json", EV / f"evodex/all_eval_g{g}.json") if f.exists()), None)
            if f:
                out[g] = {i: dict(goals=r["goals_per_episode"], sem=r["sem"], cell=cells[i], kind="trained", src=str(f.relative_to(REPO)))
                          for i, r in json.loads(f.read_text()).items()}
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{path.relative_to(REPO)}: {len(rows)} rows")


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def qd_stats(best):
    v = np.array(list(best.values())) if best else np.zeros(0)
    return dict(qd_score=r4(v.sum()), cells_reached=len(v), cells_ge1=int((v >= 1).sum()), cells_ge10=int((v >= 10).sum()),
                cells_reached_feasible=sum(c in FEASIBLE for c in best))


def main(designs=True):
    P, RE, STEPS = {}, {}, {}
    for m, _ in METHODS:
        if m == "evodex":
            P[m], st = evodex_population(); cum = np.cumsum([st[g] for g in sorted(st)]) / 1e9
            STEPS[m] = {g: float(c) for g, c in zip(sorted(st), cum)}
        else:
            P[m] = shared_population(m); STEPS[m] = {g: (g + 1) * STEP_B for g in P[m]}
        RE[m] = reevals(m, P[m])
    name = dict(METHODS)
    peak, avg, qd, long_rows, gaps = [], [], [], [], []
    for m, _ in METHODS:
        cum_best = {"train_label": {}, "reeval": {}}; run_lab = run_re = -np.inf; n_cum = {"train_label": 0, "reeval": 0}
        for g in sorted(P[m]):
            pop = P[m][g]; y = np.array([d["label"] for d in pop]); re = RE[m].get(g)
            base = dict(method=m, method_label=name[m], generation=g, env_steps_B=round(STEPS[m][g], 4))
            # ---- 1. peak
            k = int(np.argmax(y)); run_lab = max(run_lab, y[k])
            row = dict(base, peak_reeval=None, peak_reeval_sem=None, peak_reeval_id=None, peak_reeval_cell=None, peak_reeval_fingers=None,
                       peak_reeval_kind=None, peak_reeval_cummax=None, n_reevaluated=0, reeval_source=None,
                       hod_peak_reeval_searched=None, hod_peak_reeval_trained=None,
                       peak_label=r4(y[k]), peak_label_id=pop[k]["id"], peak_label_cell=pop[k]["cell"], peak_label_fingers=fingers_of(pop[k]["cell"]),
                       peak_label_cummax=r4(run_lab), population=len(pop))
            if re:
                i = max(re, key=lambda j: re[j]["goals"]); run_re = max(run_re, re[i]["goals"])
                row.update(peak_reeval=r4(re[i]["goals"]), peak_reeval_sem=r4(re[i]["sem"]), peak_reeval_id=i, peak_reeval_cell=re[i]["cell"],
                           peak_reeval_fingers=fingers_of(re[i]["cell"]), peak_reeval_kind=re[i]["kind"], peak_reeval_cummax=r4(run_re),
                           n_reevaluated=len(re), reeval_source=sorted({v["src"] for v in re.values()})[0])
                if m == "hod":
                    for kind in ("searched", "trained"):
                        row[f"hod_peak_reeval_{kind}"] = r4(max(v["goals"] for v in re.values() if v["kind"] == kind))
            else:
                gaps.append((m, g))
            peak.append(row)
            # ---- 2. average
            ys = np.sort(y)[::-1]
            avg.append(dict(base, population=len(y), mean=r4(y.mean()), sem=r4(y.std(ddof=1) / np.sqrt(len(y))), median=r4(np.median(y)),
                            top32_mean=r4(ys[:32].mean()), top32_n=min(32, len(y)), share_ge1=r4((y >= 1).mean()),
                            mean_episodes_per_design=r4(np.mean([d["episodes"] for d in pop])),
                            reeval_mean=r4(np.mean([v["goals"] for v in re.values()])) if re else None,
                            reeval_top32_mean=r4(np.mean(sorted([v["goals"] for v in re.values()])[::-1][:32])) if re else None,
                            n_reevaluated=len(re) if re else 0))
            # ---- 3. QD (one niche space: v15 MAP-Elites cells)
            for basis, items in (("train_label", [(d["cell"], d["label"]) for d in pop]),
                                 ("reeval", [(v["cell"], v["goals"]) for v in re.values()] if re else None)):
                if items is None:
                    qd.append(dict(base, basis=basis, available=0)); continue
                gen_best = {}
                for c, v in items:
                    gen_best[c] = max(gen_best.get(c, -1.0), v); cum_best[basis][c] = max(cum_best[basis].get(c, -1.0), v)
                n_cum[basis] += len(items)
                s_cum = qd_stats(cum_best[basis]); s_gen = qd_stats(gen_best)
                qd.append(dict(base, basis=basis, available=1, n_designs_gen=len(items), n_designs_cum=n_cum[basis],
                               **{f"{k}_cum": v for k, v in s_cum.items()}, **{f"{k}_gen": v for k, v in s_gen.items()}))
            # ---- long table
            for d in pop:
                rv = re.get(d["id"]) if re else None
                long_rows.append(dict(method=m, generation=g, env_steps_B=round(STEPS[m][g], 4), id=d["id"], cell=d["cell"],
                                      fingers=fingers_of(d["cell"]), train_label=r4(d["label"]), episodes=d["episodes"],
                                      reeval=r4(rv["goals"]) if rv else None, reeval_sem=r4(rv["sem"]) if rv else None, kind="trained"))
            if m == "hod" and re:                                   # the searched designs are not in the trained population
                for i, v in re.items():
                    if v["kind"] == "searched":
                        long_rows.append(dict(method=m, generation=g, env_steps_B=round(STEPS[m][g], 4), id=i, cell=v["cell"],
                                              fingers=fingers_of(v["cell"]), train_label=None, episodes=None, reeval=r4(v["goals"]),
                                              reeval_sem=r4(v["sem"]), kind="hod_searched"))
    # QD: fill unavailable rows' columns
    cols = max((r for r in qd if r.get("available")), key=len).keys()
    qd = [{c: r.get(c) for c in cols} for r in qd]
    write_csv(OUT / "peak_fitness.csv", peak); write_csv(OUT / "avg_fitness.csv", avg); write_csv(OUT / "qd.csv", qd)
    with gzip.open(OUT / "designs_long.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0])); w.writeheader(); w.writerows(long_rows)
    print(f"designs_long.csv.gz: {len(long_rows)} rows")
    gl = [dict(method=m, generation=g, env_steps_B=round(STEPS[m][g], 4), has_train_labels=1, has_reeval=0) for m, g in gaps]
    write_csv(OUT / "reeval_gaps.csv", gl or [dict(method="", generation="", env_steps_B="", has_train_labels="", has_reeval="")])
    if designs:
        qualitative(P, RE, STEPS)


# ------------------------------------------------------------------ 4. qualitative: self-contained URDF folders
def qualitative(P, RE, STEPS):
    D = OUT / "designs"
    if D.exists():
        shutil.rmtree(D)
    rows = []
    for m, label in METHODS:
        spec = {d["id"]: d["spec"] for p in P[m].values() for d in p}
        lab = {(g, d["id"]): d["label"] for g, p in P[m].items() for d in p}
        if m == "hod":
            for d in V15.glob("exp1_hod_search/g*/eval_manifest.json"):
                spec.update({h["id"]: h["spec"] for h in json.loads(d.read_text())["hands"]})
        # pool: each re-evaluated design at its best re-evaluation
        pool = {}
        for g, re in RE[m].items():
            for i, v in re.items():
                if i not in pool or v["goals"] > pool[i]["score"]:
                    pool[i] = dict(id=i, generation=g, score=v["goals"], sem=v["sem"], score_source="reeval_100ep", cell=v["cell"],
                                   kind=v["kind"], train_label=lab.get((g, i)))
        # fallback pool: every trained design at its best training label
        tpool = {}
        for g, p in P[m].items():
            for d in p:
                if d["id"] not in tpool or d["label"] > tpool[d["id"]]["score"]:
                    tpool[d["id"]] = dict(id=d["id"], generation=g, score=d["label"], sem=None, score_source="train_label",
                                          cell=d["cell"], kind="trained", train_label=d["label"])
        # generations without a re-evaluation yet: their top 5 trained designs enter at their training label (flagged)
        for g in sorted(set(P[m]) - set(RE[m])):
            for d in sorted(P[m][g], key=lambda d: -d["label"])[:5]:
                if d["id"] not in pool or (pool[d["id"]]["score_source"] == "train_label" and d["label"] > pool[d["id"]]["score"]):
                    pool[d["id"]] = dict(id=d["id"], generation=g, score=d["label"], sem=None, score_source="train_label",
                                         cell=d["cell"], kind="trained", train_label=d["label"])
        ranked = sorted(pool.values(), key=lambda r: -r["score"])
        sel = [("top5_overall", k + 1, r) for k, r in enumerate(ranked[:5])]
        for n in range(2, 7):
            c = [r for r in ranked if fingers_of(r["cell"]) == n]
            if not c:
                c = sorted((r for r in tpool.values() if fingers_of(r["cell"]) == n), key=lambda r: -r["score"])
            if c:
                sel.append((f"best_{n}_fingers", 1, c[0]))
        gl = max(P[m])                                   # the final trained generation
        fin = sorted(([dict(id=i, generation=gl, score=v["goals"], sem=v["sem"], score_source="reeval_100ep", cell=v["cell"], kind=v["kind"],
                            train_label=lab.get((gl, i))) for i, v in RE[m][gl].items()] if gl in RE[m] else
                      [dict(id=d["id"], generation=gl, score=d["label"], sem=None, score_source="train_label", cell=d["cell"], kind="trained",
                            train_label=d["label"]) for d in P[m][gl]]), key=lambda r: -r["score"])
        sel += [(f"final_gen{gl}_top5", k + 1, r) for k, r in enumerate(fin[:5])]
        for cat, rank, r in sel:
            src = (REPO / spec[r["id"]]).parent
            fold = f"{cat}/{rank:02d}_g{r['generation']}_{r['score']:.2f}gpe_{r['id']}" if not cat.startswith("best_") else \
                f"{cat}/g{r['generation']}_{r['score']:.2f}gpe_{r['id']}"
            dst = D / m / fold; shutil.copytree(src, dst)
            urdf = next(dst.glob("*.urdf"))
            s = json.loads(next(dst.glob("*.spec.json")).read_text())
            rows.append(dict(method=m, method_label=label, category=cat, rank=rank, id=r["id"], generation=r["generation"],
                             env_steps_B=round(STEPS[m][r["generation"]], 4), score=r4(r["score"]), score_sem=r4(r["sem"]),
                             score_source=r["score_source"], train_label=r4(r["train_label"]), kind=r["kind"], cell=r["cell"],
                             fingers=fingers_of(r["cell"]), motors=len(s["hand_joint_names"]),
                             folder=str(dst.relative_to(D)), urdf=str(urdf.relative_to(D)), source_dir=str(src.relative_to(REPO))))
    write_csv(D / "index.csv", rows)


if __name__ == "__main__":
    main(designs="--no-designs" not in sys.argv)
