"""Real assets for the paper's method figure (Fig. 2, CoEvolve_Overleaf/figures/fig2_method_pipeline.png) from the v15
MAP-Elites co-evolution run ("ours", debug_outputs/coevolve/v15/evo_xsec) -- 4 Dec 2026.

Writes plot_figures/data/v15/ours_map_elites/{population,mutation_traces,value_functions,tokens}/ (see the README.md
there). Reads debug_outputs/ only; imports the grammar / value-net code read-only, exactly as
experiments/30nov_v15_evo/coevolve_v15e.py does (v3.configure("v10"), value_tokens_v3.install()).

    .venv_isaacsim/bin/python plot_figures/data/_build/build_v15_method.py all            (from the repo root)
    .venv_isaacsim/bin/python plot_figures/data/_build/build_v15_method.py population     (or traces / worked /
                                                                                          lineages / value / tokens)
Every step covers every trained generation it finds, so re-run it as the run reaches gen 29. CPU only; at most
--workers (default 8) niced processes. `traces` is the slow one (~20-30 min: it re-derives each admitted child's edit).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path[:0] = [str(R), str(R / "experiments/05nov_noevolution/studies"), str(R / "experiments/30nov_v15_seed")]
from hand_sampler.grammar import v3  # noqa: E402
v3.configure("v10")                    # the run's grammar (coevolve_v15e.py does the same at import)

RUN = R / "debug_outputs/coevolve/v15/evo_xsec"
OUT = R / "plot_figures/data/v15/ours_map_elites"
K_ROUNDS = 5
HAND_FILES = (".urdf", ".spec.json", ".design.json")
SEED_INFO = 0


# ------------------------------------------------------------------------------------------------ run access helpers
def gd(g: int) -> Path:
    return RUN / f"gen_{g:04d}"


def trained_gens() -> list[int]:
    return sorted(int(p.name[4:]) for p in RUN.glob("gen_*") if (p / "labels.json").exists())


def searched_gens() -> list[int]:
    """Generations whose search (after training) has all K round logs."""
    return sorted(int(p.parent.parent.name[4:]) for p in RUN.glob(f"gen_*/search/round_{K_ROUNDS:02d}_children.jsonl.gz"))


@lru_cache(None)
def registry() -> dict:
    return json.loads((RUN / "designs.json").read_text())


@lru_cache(None)
def manifest(g: int) -> list[dict]:
    p = gd(g) / "manifest.json"
    return json.loads(p.read_text())["hands"] if p.exists() else []


@lru_cache(None)
def labels(g: int) -> dict:
    p = gd(g) / "labels.json"
    return json.loads(p.read_text()) if p.exists() else {}


@lru_cache(None)
def archive(g: int) -> dict:
    p = gd(g) / "archive.json"
    return json.loads(p.read_text()) if p.exists() else {}


@lru_cache(None)
def trained_history() -> dict:
    """id -> [(gen, goals/ep, episodes)] over every trained generation."""
    out = defaultdict(list)
    for g in trained_gens():
        lab = labels(g)
        for h in manifest(g):
            if h["id"] in lab:
                out[h["id"]].append((g, lab[h["id"]][0], lab[h["id"]][1]))
    return dict(out)


def counts(design: dict) -> tuple[int, int]:
    """(motors, fingers): every joint of the grammar is one actuated hinge (== len(spec hand_joint_names))."""
    return sum(len(f["joints"]) for f in design["fingers"]), len(design["fingers"])


def parse_child_id(cid: str):
    """'g0025r04_012345' -> (born generation 25, round 4, search log in gen_0024); None for gen-0 seeds."""
    if len(cid) > 9 and cid[0] == "g" and cid[5] == "r" and cid[8] == "_" and cid[1:5].isdigit():
        return int(cid[1:5]), int(cid[6:8])
    return None


def round_log(g: int, r: int) -> Path:
    return gd(g) / "search" / f"round_{r:02d}_children.jsonl.gz"


def iter_round(g: int, r: int, admitted_only: bool = False):
    with gzip.open(round_log(g, r), "rt") as fh:
        for line in fh:
            if admitted_only and '"admitted": true' not in line:
                continue
            yield json.loads(line)


def lookup_children(ids) -> dict:
    """Round-log records (with designs) of search children, by id; scans only the files they live in."""
    want = defaultdict(set)
    for i in ids:
        p = parse_child_id(i)
        if p:
            want[(p[0] - 1, p[1])].add(i)
    out = {}
    for (g, r), s in want.items():
        heads = {f'{{"id": "{i}"' for i in s}
        with gzip.open(round_log(g, r), "rt") as fh:
            for line in fh:
                if line[:24] in heads:
                    o = json.loads(line)
                    out[o["id"]] = {**o, "search_gen": g, "round": r}
                    if len(out) and all(i in out for i in s):
                        break
    return out


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else ["empty"])
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------------------------ hand folders
def copy_hand(hid: str, dst: Path) -> Path:
    """Copy a built hand (URDF + palm.obj + spec + design; the URDF's mesh path is already the relative 'palm.obj')."""
    src = (R / registry()[hid]["spec"]).parent
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name == "palm.obj" or f.name.endswith(HAND_FILES):
            shutil.copy2(f, dst / f.name)
    return dst


def build_hand(hid: str, design: dict, dst: Path) -> Path:
    """A search child that never entered the archive has no URDF on disk: build it with the run's own builder
    (v3.build, as coevolve_v15e._build does), into dst."""
    if dst.exists():
        shutil.rmtree(dst)
    v3.build(v3.hand_from_dict(design), hid, dst)
    return dst


def hand_folder(hid: str, design: dict | None, dst: Path) -> tuple[Path, str]:
    """(folder, 'copied' | 'rebuilt'): copy the run's own build if there is one, else rebuild from the logged design."""
    if hid in registry() and registry()[hid].get("spec"):
        if dst.exists():
            shutil.rmtree(dst)
        return copy_hand(hid, dst), "copied"
    return build_hand(hid, design, dst), "rebuilt"


# ------------------------------------------------------------------------------------------------ edits
def edit_desc(op: str, e) -> str:
    if e is None or e == "":
        return ""
    try:
        if op == "move_finger":
            i, dy, dz = e; return f"finger {i}: base moved {dy:+d} mm in y, {dz:+d} mm in z"
        if op == "turn_finger":
            i, s = e; return f"finger {i}: facing {s:+d} deg"
        if op == "tilt_finger":
            i, s = e; return f"finger {i}: tilt {s:+d} deg"
        if op == "length":
            i, j, L = e; return f"finger {i}: link {j} set to {L} mm"
        if op == "kind":
            i, j = e; return f"finger {i}: joint {j} kind switched (flexion/abduction; a non-knuckle base cycles flex->abd->roll)"
        if op == "add_finger":
            i, y, z = e; return f"copy of finger {i} added at palm grid spot y={y}, z={z} mm (before re-centring)"
        if op == "remove_finger":
            return f"finger {int(e)} removed"
        if op == "add_joint":
            i, pos, kind, L = e; return f"finger {i}: {kind} joint inserted at position {pos} carrying a {L} mm link"
        if op == "remove_joint":
            i, j = e; return f"finger {i}: joint {j} and its link removed"
        if op == "roll_finger":
            i, s = e; return f"finger {i}: rolled {s:+d} deg about its own length"
        if op == "base_type":
            return f"every finger's base switched to {e}"
        if op == "skew":
            i, j, az, el = e; return f"finger {i}: joint {j} axis set to azimuth {az}, elevation {el} deg"
        if op == "width":
            return f"finger width set to {e} mm"
    except (TypeError, ValueError):
        pass
    return json.dumps(e)


def _key(d: dict) -> str:
    return json.dumps(d, sort_keys=True)


def derive_edit(parent: dict, child: dict, op: str):
    """The move of operator `op` that turns `parent` into `child` (v3_ops: child = v3.centred(op.apply(parent, mv))).
    Returns (move, number of moves giving the same child); (None, 0) if none does. Order-free and exact: it does not
    need the search's RNG stream. add_finger: the new finger is the last one, so its pre-centring spot is found from
    the re-centring offset instead of trying all ~600 spots."""
    from hand_sampler.grammar import v3_ops
    h = v3.hand_from_dict(parent)
    target = _key(child)
    o = v3_ops.OPERATOR_BY_NAME[op]
    if op == "add_finger":
        c0 = child["fingers"][0]; p0 = parent["fingers"][0]; new = child["fingers"][-1]
        dy, dz = p0["y"] - c0["y"], p0["z"] - c0["z"]
        moves = [(i, new["y"] + dy, new["z"] + dz) for i in range(len(parent["fingers"]))]
    else:
        moves = o.moves(h)
    hits = []
    for mv in moves:
        try:
            c = v3.centred(o.apply(h, mv))
        except Exception:
            continue
        if _key(v3.hand_to_dict(c)) == target:
            hits.append(mv)
    if not hits:
        return None, 0
    mv = hits[0]
    return (list(mv) if isinstance(mv, tuple) else mv), len(hits)


# ------------------------------------------------------------------------------------------------ 1. population
def population(args) -> None:
    rng_master = 20261204
    for g in trained_gens():
        lab, man, reg = labels(g), manifest(g), registry()
        rows = []
        for h in man:
            if h["id"] not in lab:
                continue
            m, f = counts(reg[h["id"]]["design"])
            rows.append(dict(id=h["id"], motors=m, fingers=f, goals=lab[h["id"]][0], episodes=lab[h["id"]][1],
                             niche=h.get("cell", h.get("niche"))))
        why = defaultdict(list)
        order = sorted(rows, key=lambda r: (-r["goals"], -r["episodes"], r["id"]))   # ties (early gens, all 0): more episodes
        for nf in range(2, 7):
            c = [r for r in order if r["fingers"] == nf]
            if c:
                why[c[0]["id"]].append(f"best_{nf}_finger")
        for nm in sorted({r["motors"] for r in rows}):
            for k, r in enumerate([r for r in order if r["motors"] == nm][:5]):
                why[r["id"]].append(f"top{k + 1}_{nm}_motors")
        rng = np.random.default_rng(rng_master + g)                    # diverse sample: 20 distinct niches, 4 per finger count
        by_cell = defaultdict(list)
        for r in rows:
            by_cell[r["niche"]].append(r)
        for nf in range(2, 7):
            cells = sorted(c for c in by_cell if c.startswith(f"f{nf}_"))
            for c in rng.permutation(cells)[:4]:
                pick = by_cell[c][int(rng.integers(len(by_cell[c])))]
                why[pick["id"]].append("random_niche_sample")
        od = OUT / "population" / f"gen_{g:02d}"
        if od.exists():
            shutil.rmtree(od)
        idx = []
        for r in rows:
            if r["id"] not in why:
                continue
            e = reg[r["id"]]
            copy_hand(r["id"], od / r["id"])
            idx.append(dict(id=r["id"], why=";".join(why[r["id"]]), motors=r["motors"], fingers=r["fingers"],
                            goals_per_episode=round(r["goals"], 4), episodes=r["episodes"], niche=r["niche"],
                            born_generation=e["born"], parent=e["parent"] or "", operator=e["operator"] or "",
                            edit=json.dumps(e["edit"]) if e["edit"] is not None else "",
                            edit_desc=edit_desc(e["operator"], e["edit"]), urdf=f"{r['id']}/{r['id']}.urdf"))
        idx.sort(key=lambda r: (r["fingers"], r["motors"], -r["goals_per_episode"]))
        write_csv(od / "index.csv", idx)
        print(f"population gen {g:2d}: {len(idx)} hands", flush=True)


# ------------------------------------------------------------------------------------------------ 2a. admitted traces
def _trace_gen(g: int):
    reg = registry()
    hist = trained_history()
    nxt_arch = {i for v in archive(g + 1).values() for i in v}
    nxt_lab = labels(g + 1)
    nxt_man = {h["id"] for h in manifest(g + 1)}
    designs, rows, stats = {}, [], Counter()
    n_logged = n_derived = n_amb = n_missing = 0
    for r in range(1, K_ROUNDS + 1):
        for o in iter_round(g, r):
            stats[(r, o["operator"], "children")] += 1
            if not o["admitted"]:
                continue
            stats[(r, o["operator"], "admitted")] += 1
            cid, p = o["id"], o["parent"]
            designs[cid] = o["design"]
            pin = p in reg
            pdesign = reg[p]["design"] if pin else designs.get(p)
            e, src = None, ""
            if cid in reg and reg[cid].get("edit") is not None:
                e, src = reg[cid]["edit"], "logged"; n_logged += 1
            elif pdesign is None:
                src = "parent_missing"; n_missing += 1
            else:
                e, n = derive_edit(pdesign, o["design"], o["operator"])
                if e is None:
                    src = "not_found"; n_missing += 1
                else:
                    src = "derived" if n == 1 else f"derived_ambiguous_{n}"; n_derived += 1; n_amb += n > 1
            h = hist.get(cid, [])
            fin = cid in nxt_arch
            stats[(r, o["operator"], "final_archive")] += fin
            rows.append(dict(child_id=cid, search_generation=g, born_generation=g + 1, round=r, parent_id=p,
                             parent_kind=("archive_member" if pin else
                                          "earlier_round_child" if p in designs else "unknown"),
                             operator=o["operator"], edit=json.dumps(e) if e is not None else "", edit_source=src,
                             edit_desc=edit_desc(o["operator"], e), niche=o["niche"], pred_value=round(o["pred"], 5),
                             in_next_archive=int(fin), trained_next_gen=int(cid in nxt_man and cid in nxt_lab),
                             goals_next_gen=round(nxt_lab[cid][0], 4) if cid in nxt_lab else "",
                             episodes_next_gen=nxt_lab[cid][1] if cid in nxt_lab else "",
                             first_trained_gen=h[0][0] if h else "", goals_first_trained=round(h[0][1], 4) if h else "",
                             times_trained=len(h)))
    out = OUT / "mutation_traces" / f"admitted_gen_{g:02d}.csv.gz"
    write_csv(out, rows, fields=list(rows[0]) if rows else ["child_id"])
    st = [dict(search_generation=g, round=r, operator=op, children=stats[(r, op, "children")],
               admitted=stats[(r, op, "admitted")], admitted_and_in_next_archive=stats[(r, op, "final_archive")])
          for (r, op) in sorted({(k[0], k[1]) for k in stats})]
    return g, len(rows), n_logged, n_derived, n_amb, n_missing, st


def traces(args) -> None:
    registry(); trained_history()                         # load once in the parent; workers fork with them
    gens = [g for g in searched_gens() if g not in args.skip]
    allst, summ = [], []
    with Pool(args.workers, initializer=os.nice, initargs=(10,)) as pool:
        for g, n, nl, nd, na, nm, st in pool.imap_unordered(_trace_gen, gens):
            print(f"traces gen {g:2d}: {n} admitted ({nl} logged edits, {nd} derived, {na} ambiguous, {nm} missing)",
                  flush=True)
            allst += st
            summ.append(dict(search_generation=g, admitted=n, edit_logged=nl, edit_derived=nd, edit_ambiguous=na,
                             edit_missing=nm))
    allst.sort(key=lambda r: (r["search_generation"], r["round"], r["operator"]))
    write_csv(OUT / "mutation_traces" / "operator_stats.csv", allst)
    write_csv(OUT / "mutation_traces" / "admitted_summary.csv", sorted(summ, key=lambda r: r["search_generation"]))


# ------------------------------------------------------------------------------------------------ value net
@lru_cache(None)
def value_net(g: int):
    import torch
    import design_value_net as dvn
    from coevolution.evolution import value_tokens_v3
    value_tokens_v3.install()
    torch.set_num_threads(4)
    net = dvn._net(dropout=0.3)
    net.load_state_dict(torch.load(gd(g) / "value_net.pt", map_location="cpu"))
    net.eval()

    def predict(ds):
        out = []
        with torch.no_grad():
            for k in range(0, len(ds), 1024):
                X, M, H = dvn.batch(ds[k:k + 1024])
                out.append(net(X, M, H).numpy())
        return np.concatenate(out) if out else np.zeros(0)
    return predict


def _fit_stats(p, y) -> dict:
    from scipy import stats
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.std(p) > 0 and np.std(y) > 0
    return dict(n=len(y), spearman=round(float(stats.spearmanr(p, y)[0]), 4) if ok else "",
                pearson=round(float(np.corrcoef(p, y)[0, 1]), 4) if ok else "",
                r2=round(float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)), 4) if np.std(y) > 0 else "",
                mae=round(float(np.mean(np.abs(y - p))), 4), label_mean=round(float(y.mean()), 4),
                pred_mean=round(float(p.mean()), 4))


def value(args) -> None:
    reg = registry()
    vd = OUT / "value_functions"
    (vd / "nets").mkdir(parents=True, exist_ok=True)
    summ = []
    for g in trained_gens():
        if not (gd(g) / "value_net.pt").exists():
            continue
        shutil.copy2(gd(g) / "value_net.pt", vd / "nets" / f"value_net_gen_{g:02d}.pt")
        f = value_net(g)
        lab = labels(g)
        ids = [h["id"] for h in manifest(g) if h["id"] in lab]
        p = f([reg[i]["design"] for i in ids])
        y = [lab[i][0] for i in ids]
        rows = [dict(id=i, motors=counts(reg[i]["design"])[0], fingers=counts(reg[i]["design"])[1],
                     niche=reg[i]["niche"], goals_per_episode=round(yy, 4), pred_value=round(float(pp), 4))
                for i, yy, pp in zip(ids, y, p)]
        write_csv(vd / f"fit_gen_{g:02d}.csv", rows)
        row = dict(generation=g, **{f"in_sample_{k}": v for k, v in _fit_stats(p, y).items()})
        lab1 = labels(g + 1)                                # out of sample: gen g's net on gen g+1's trained designs
        ids1 = [h["id"] for h in manifest(g + 1) if h["id"] in lab1]
        if ids1:
            p1 = f([reg[i]["design"] for i in ids1])
            y1 = [lab1[i][0] for i in ids1]
            new = np.array([reg[i]["born"] == g + 1 for i in ids1])
            row.update({f"next_gen_{k}": v for k, v in _fit_stats(p1, y1).items()})
            if new.sum() > 2:
                row.update({f"next_gen_new_children_{k}": v for k, v in
                            _fit_stats(p1[new], np.asarray(y1)[new]).items()})
            write_csv(vd / f"next_gen_{g:02d}.csv", [dict(id=i, born_generation=reg[i]["born"],
                                                          goals_per_episode_next_gen=round(yy, 4),
                                                          pred_value=round(float(pp), 4))
                                                     for i, yy, pp in zip(ids1, y1, p1)])
        if round_log(g, 1).exists():                        # check: this CPU reload reproduces the search's logged V(d)
            recs = []
            for o in iter_round(g, 1):
                recs.append(o)
                if len(recs) >= 256:
                    break
            q = f([o["design"] for o in recs])
            row["check_max_abs_diff_vs_logged_pred"] = round(float(np.max(np.abs(q - [o["pred"] for o in recs]))), 6)
        summ.append(row)
        print(f"value gen {g:2d}: " + ", ".join(f"{k}={v}" for k, v in row.items() if "spearman" in k or "r2" in k
                                                 or "check" in k), flush=True)
    keys = list(dict.fromkeys(k for r in summ for k in r))
    write_csv(vd / "fit_summary.csv", summ, fields=keys)


# ------------------------------------------------------------------------------------------------ 2b. worked example
def worked(args) -> None:
    """One parent of the search after training gen G (default: the last searched gen whose children were trained), all
    of its round-1 children (one per operator), their V(d), admitted or not, the cell's admission threshold."""
    reg = registry()
    g = args.gen if args.gen is not None else max(x for x in searched_gens() if (gd(x + 1) / "labels.json").exists())
    lab, lab1 = labels(g), labels(g + 1)
    kids = defaultdict(list)
    for o in iter_round(g, 1):
        kids[o["parent"]].append(o)
    arch = archive(g)
    members = [i for v in arch.values() for i in v]
    f = value_net(g)
    pred_m = dict(zip(members, f([reg[i]["design"] for i in members]).tolist()))
    # admission threshold per cell after round 1: the per_cell-th best of (members, round-1 children) by V(d)
    per_cell = json.loads((RUN / "config.json").read_text())["per_cell"]
    pool = defaultdict(list)
    for i in members:
        pool[reg[i]["niche"]].append(pred_m[i])
    for cs in kids.values():
        for o in cs:
            pool[o["niche"]].append(o["pred"])
    thr = {c: (sorted(v, reverse=True)[per_cell - 1] if len(v) >= per_cell else float("-inf")) for c, v in pool.items()}
    if args.parent:
        parent = args.parent
    else:                                                   # a parent that reads well: 3-4 fingers, trained, scoring,
        cand = []                                          # an admitted add_finger AND a rejected move_finger child
        for p, cs in kids.items():
            if p not in lab or p not in reg:
                continue
            ops = {(o["operator"], o["admitted"]) for o in cs}
            if not (("add_finger", True) in ops and ("move_finger", False) in ops):
                continue
            nf = counts(reg[p]["design"])[1]
            n_tr = sum(o["id"] in lab1 for o in cs)
            cand.append((nf in (3, 4), n_tr >= 2, lab[p][0], p))
        cand.sort(reverse=True)
        write_csv(OUT / "mutation_traces" / "worked_example" / "candidate_parents.csv",
                  [dict(parent=c[3], three_or_four_fingers=int(c[0]), two_plus_children_trained=int(c[1]),
                        parent_goals=round(c[2], 3)) for c in cand[:30]])
        parent = cand[0][3]
    wd = OUT / "mutation_traces" / "worked_example"
    for d in wd.glob("*"):
        if d.is_dir():
            shutil.rmtree(d)
    hand_folder(parent, None, wd / f"parent_{parent}")
    pm, pf = counts(reg[parent]["design"])
    rows = [dict(role="parent", id=parent, operator="", edit="", edit_desc="", niche=reg[parent]["niche"],
                 motors=pm, fingers=pf, pred_value=round(pred_m.get(parent, float("nan")), 4), cell_threshold_round1="",
                 admitted_round1="", in_next_archive=int(parent in {i for v in archive(g + 1).values() for i in v}),
                 goals_this_gen=round(lab[parent][0], 4), goals_next_gen=round(lab1[parent][0], 4) if parent in lab1 else "",
                 folder=f"parent_{parent}", build="copied")]
    nxt = {i for v in archive(g + 1).values() for i in v}
    for o in sorted(kids[parent], key=lambda o: (not o["admitted"], -o["pred"])):
        tag = "admitted" if o["admitted"] else "rejected"
        folder = f"child_{tag}_{o['operator']}_{o['id']}"
        _, how = hand_folder(o["id"], o["design"], wd / folder)
        e, n = derive_edit(reg[parent]["design"], o["design"], o["operator"])
        m, fc = counts(o["design"])
        rows.append(dict(role="child", id=o["id"], operator=o["operator"], edit=json.dumps(e) if e is not None else "",
                         edit_desc=edit_desc(o["operator"], e), niche=o["niche"], motors=m, fingers=fc,
                         pred_value=round(o["pred"], 4), cell_threshold_round1=round(thr[o["niche"]], 4),
                         admitted_round1=int(o["admitted"]), in_next_archive=int(o["id"] in nxt), goals_this_gen="",
                         goals_next_gen=round(lab1[o["id"]][0], 4) if o["id"] in lab1 else "", folder=folder, build=how))
    write_csv(wd / "worked_example.csv", rows)
    (wd / "meta.json").write_text(json.dumps({"search_generation": g, "children_born": g + 1, "round": 1,
                                              "parent": parent, "value_net": f"gen_{g:04d}/value_net.pt",
                                              "per_cell": per_cell, "child_margin_std": 0.0}, indent=1))
    print(f"worked example: gen {g} search, parent {parent}, {len(rows) - 1} children "
          f"({sum(r['admitted_round1'] == 1 for r in rows[1:])} admitted)", flush=True)


# ------------------------------------------------------------------------------------------------ 2c. lineages
def ancestry(hid: str) -> list[dict]:
    """[seed, ..., hid]: each node {id, design, parent, operator, born, round, pred, in_registry}."""
    reg = registry()
    chain, cur, pending = [], hid, []
    while cur is not None:
        if cur in reg:
            e = reg[cur]
            p = parse_child_id(cur)
            chain.append(dict(id=cur, design=e["design"], parent=e["parent"], operator=e["operator"], edit=e["edit"],
                              niche=e["niche"], born=e["born"], round=p[1] if p else 0, in_registry=True))
        else:
            rec = lookup_children([cur]).get(cur)
            if rec is None:
                chain.append(dict(id=cur, design=None, parent=None, operator=None, edit=None, niche="", born="",
                                  round="", in_registry=False, missing=True))
                break
            chain.append(dict(id=cur, design=rec["design"], parent=rec["parent"], operator=rec["operator"], edit=None,
                              niche=rec["niche"], born=rec["search_gen"] + 1, round=rec["round"], in_registry=False,
                              pred=rec["pred"]))
        cur = chain[-1]["parent"]
    chain = chain[::-1]
    # the logged V(d) of every search child on the path (one scan per file)
    preds = lookup_children([n["id"] for n in chain if "pred" not in n and parse_child_id(n["id"])])
    for n in chain:
        if "pred" not in n and n["id"] in preds:
            n["pred"] = preds[n["id"]]["pred"]
    for a, b in zip(chain, chain[1:]):
        if b.get("edit") is None and a.get("design") and b.get("design"):
            e, k = derive_edit(a["design"], b["design"], b["operator"])
            b["edit"], b["edit_source"] = e, ("derived" if k == 1 else f"derived_ambiguous_{k}" if k else "not_found")
        elif b.get("edit") is not None:
            b["edit_source"] = "logged"
    return chain


def lineages(args) -> None:
    reg = registry()
    G = trained_gens()[-1]
    lab = labels(G)
    rows = [(i, lab[i][0], *counts(reg[i]["design"])) for i in (h["id"] for h in manifest(G)) if i in lab]
    rows.sort(key=lambda r: -r[1])
    picks = []
    for nf in (3, 4, 5):
        best = next(r for r in rows if r[3] == nf)
        picks.append((best[0], f"best_{nf}_finger_gen{G}"))
    for nf in (2, 6):                                       # plus the best 2- and 6-finger hands if not already picked
        best = next((r for r in rows if r[3] == nf), None)
        if best and best[0] not in {p[0] for p in picks}:
            picks.append((best[0], f"best_{nf}_finger_gen{G}"))
    if rows[0][0] not in {p[0] for p in picks}:
        picks.insert(0, (rows[0][0], f"best_overall_gen{G}"))
    ld = OUT / "mutation_traces" / "lineages"
    if ld.exists():
        shutil.rmtree(ld)
    hist = trained_history()
    overview = []
    for hid, why in picks:
        chain = ancestry(hid)
        d = ld / f"{why}_{hid}"
        steps = []
        for k, n in enumerate(chain):
            folder = f"step_{k:02d}_{n['id']}"
            how = ""
            if n.get("design") is not None or n["id"] in reg:
                _, how = hand_folder(n["id"], n.get("design"), d / folder)
            h = hist.get(n["id"], [])
            m, fc = counts(n["design"]) if n.get("design") else ("", "")
            steps.append(dict(step=k, id=n["id"], born_generation=n["born"], search_round=n["round"],
                              operator=n["operator"] or "seed" if k == 0 else n["operator"] or "",
                              edit=json.dumps(n.get("edit")) if n.get("edit") is not None else "",
                              edit_source=n.get("edit_source", ""), edit_desc=edit_desc(n["operator"], n.get("edit")),
                              niche=n["niche"], motors=m, fingers=fc,
                              pred_value=round(n["pred"], 4) if n.get("pred") is not None else "",
                              in_archive=int(n["in_registry"]),
                              trained_generations=";".join(str(x[0]) for x in h),
                              goals_per_episode_by_gen=";".join(f"{x[0]}:{x[1]:.3f}" for x in h),
                              folder=folder if how else "", build=how, missing=int(bool(n.get("missing")))))
        write_csv(d / "lineage.csv", steps)
        ops = Counter(s["operator"] for s in steps[1:])
        overview.append(dict(lineage=d.name, final_id=hid, why=why, final_goals_gen=round(lab[hid][0], 3),
                             seed=chain[0]["id"], steps=len(steps) - 1,
                             generations_spanned=f"{chain[0]['born']}-{chain[-1]['born']}",
                             complete_to_seed=int(chain[0]["born"] == 0 and not chain[0].get("missing")),
                             operators=";".join(f"{o}x{c}" for o, c in ops.most_common())))
        print(f"lineage {why} {hid}: {len(steps) - 1} steps back to {chain[0]['id']}", flush=True)
    write_csv(ld / "lineages_overview.csv", overview)


# ------------------------------------------------------------------------------------------------ 4. tokens
VN_SLOT_FIELDS = ["joint_point_x", "joint_point_y", "joint_point_z", "axis_x", "axis_y", "axis_z",
                  "link_x", "link_y", "link_z", "limit_lo", "limit_hi", "present"]


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def policy_static_tokens(spec_path: Path) -> dict:
    """The static (per-design) part of the policy's joint tokens at the zero pose, Kit-free: what
    inhand_olympics/observations.py computes from the simulated bodies -- joint_origin (the joint's child-body origin
    from the palm centre), joint_axis (unit, +q right-hand rule) and joint_link_vec (joint -> next joint or fingertip),
    all in the canonical palm frame, metres. Local axes / link vectors via env._axes_and_link_vecs's own function
    (design_space.joint_axes_and_link_vectors); poses by URDF forward kinematics at q = 0."""
    import xml.etree.ElementTree as ET
    from hand_sampler.build import palm_keypoints
    from hand_sampler.design_space import joint_axes_and_link_vectors
    s = json.loads(spec_path.read_text())
    urdf = spec_path.parent / Path(s["urdf"]).name
    names = s["hand_joint_names"]
    root = ET.parse(urdf).getroot()
    T = {s["palm_body"]: np.eye(4)}
    js = root.findall("joint")
    for _ in range(len(js)):
        for j in js:
            par, ch = j.find("parent").get("link"), j.find("child").get("link")
            if par in T and ch not in T:
                o = j.find("origin")
                xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
                rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
                A = np.eye(4); A[:3, :3] = _rpy(*rpy); A[:3, 3] = xyz
                T[ch] = T[par] @ A
    child = {j.get("name"): j.find("child").get("link") for j in js}
    ax, lv = joint_axes_and_link_vectors(str(urdf), names, s["fingertip_body_names"], s["fingertip_offsets"])
    kp = palm_keypoints(tuple(s["palm_centre_ours"]), tuple(s["palm_extents_ours"]), frame=np.asarray(s["palm_frame"]))
    e = kp[1:] - kp[:1]
    Rp = (e / np.linalg.norm(e, axis=1, keepdims=True)).T              # env.palm_frame_quat as a matrix
    c = np.asarray(s["palm_centre_in_palm_body"], float)
    out = {}
    for k, n in enumerate(names):
        Tc = T[child[n]]
        out[n] = dict(joint_origin=(Rp.T @ (Tc[:3, 3] - c)).tolist(), joint_axis=(Rp.T @ Tc[:3, :3] @ ax[k]).tolist(),
                      joint_link_vec=(Rp.T @ Tc[:3, :3] @ lv[k]).tolist())
    return out


def tokens_for(hid: str, design: dict, spec_path: Path) -> tuple[dict, list[dict]]:
    from coevolution.evolution import value_tokens_v3
    tok, hv = value_tokens_v3.finger_tokens(design)
    hand = v3.hand_from_dict(design)
    pol = policy_static_tokens(spec_path)
    rows, fingers = [], []
    for i, f in enumerate(hand.fingers):
        slots = []
        for j in range(5):
            present = j < len(f.joints)
            vn = tok[i, 12 * j:12 * j + 12].tolist()
            kind = v3.range_kind(f, f.joints[j]) if present else ""
            pt = pol.get(f"f{i}_j{j}") if present else None
            slot = dict(slot=j, present=int(present), kind=kind,
                        axis_deg=list(map(int, f.joints[j].axis)) if present else None,
                        link_mm=int(f.joints[j].length) if present else None,
                        value_net=dict(zip(VN_SLOT_FIELDS, map(float, vn))),
                        policy_static=pt)
            slots.append(slot)
            rows.append(dict(hand=hid, finger=i, slot=j, present=int(present), kind=kind,
                             axis_azimuth_deg=slot["axis_deg"][0] if present else "",
                             axis_elevation_deg=slot["axis_deg"][1] if present else "",
                             link_mm=slot["link_mm"] if present else "",
                             **{f"vn_{k}": round(v, 5) for k, v in slot["value_net"].items()},
                             vn_finger_joint_count=round(float(tok[i, -1]), 3),
                             **{f"pol_{fld}_{a}": (round(pt[fld][q], 5) if pt else 0.0)
                                for fld in ("joint_origin", "joint_axis", "joint_link_vec")
                                for q, a in enumerate("xyz")}))
        fingers.append(dict(finger=i, base_type=v3.base_type(f), n_joints=len(f.joints), y_mm=f.y, z_mm=f.z,
                            facing_deg=f.facing, tilt_deg=f.tilt, roll_deg=v3.roll_of(f), slots=slots,
                            value_net_token=[round(float(x), 5) for x in tok[i]]))
    m, nf = counts(design)
    doc = dict(id=hid, fingers=nf, motors=m, value_net_hand_vector=dict(fingers_over_6=float(hv[0]), motors_over_25=float(hv[1])),
               finger_tokens=fingers)
    return doc, rows


def tokens(args) -> None:
    reg = registry()
    td = OUT / "tokens"
    if td.exists():
        shutil.rmtree(td)
    td.mkdir(parents=True)
    picks = []                                          # (id, why, folder holding its spec)
    wd = OUT / "mutation_traces" / "worked_example"
    if (wd / "worked_example.csv").exists():
        for r in csv.DictReader(open(wd / "worked_example.csv")):
            picks.append((r["id"], f"worked_example_{r['role']}", wd / r["folder"]))
    G = trained_gens()[-1]
    pop = OUT / "population" / f"gen_{G:02d}"
    if (pop / "index.csv").exists():
        for r in csv.DictReader(open(pop / "index.csv")):
            if "best_" in r["why"] and "_finger" in r["why"]:
                picks.append((r["id"], f"population_gen{G}_" + [w for w in r["why"].split(";") if w.endswith("_finger")][0],
                              pop / r["id"]))
    pop0 = OUT / "population" / "gen_00"
    if (pop0 / "index.csv").exists():
        for r in list(csv.DictReader(open(pop0 / "index.csv")))[:3]:
            picks.append((r["id"], "population_gen0_seed", pop0 / r["id"]))
    allrows, seen = [], set()
    for hid, why, folder in picks:
        if hid in seen:
            continue
        seen.add(hid)
        design = json.loads(next(folder.glob("*.design.json")).read_text())
        design = design.get("design", design)
        doc, rows = tokens_for(hid, design, next(folder.glob("*.spec.json")))
        doc["why"] = why
        doc["urdf_folder"] = str(folder.relative_to(OUT))
        (td / f"{hid}.json").write_text(json.dumps(doc, indent=1))
        allrows += [dict(why=why, **r) for r in rows]
    write_csv(td / "tokens_long.csv", allrows)
    print(f"tokens: {len(seen)} hands, {len(allrows)} finger-slot rows", flush=True)


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("population", "traces", "value", "worked", "lineages", "tokens", "all"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip", type=int, nargs="*", default=[], help="traces: search generations to skip")
    ap.add_argument("--gen", type=int, default=None, help="worked: which generation's search")
    ap.add_argument("--parent", default=None, help="worked: force this parent id")
    a = ap.parse_args()
    os.nice(10)
    steps = ["population", "value", "worked", "lineages", "tokens", "traces"] if a.step == "all" else [a.step]
    for s in steps:
        globals()[s](a)


if __name__ == "__main__":
    main()
