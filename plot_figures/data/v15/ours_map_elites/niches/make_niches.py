"""v15 MAP-Elites niche table + per-niche URDF folders (4 Dec 2026, for Fig. 3 "we discover diverse hand designs").

Reads debug_outputs/coevolve/v15/evo_xsec (read-only):
  gen_GGGG/archive.json   cell -> member ids (up to 10) -- the archive the gen-G training sample was drawn from
  gen_*/labels.json       id -> [goals/ep, episodes, ...]; a member's score = its MOST RECENT label at or before gen G
  gen_*/manifest.json     spec paths;  designs.json  registry (design, born, parent, operator, spec)
G defaults to the newest generation with both policy.pth and labels.json (the run continues to gen 29: just re-run).

Writes (next to this script):
  niches_gen<G>.csv       one row per cell of the full 1,512-cell grid (feasible or not), axes decoded, top 3 members
  members_gen<G>.csv      every archive member, ranked inside its cell
  urdfs/<cell>/rank<k>_<id>_<goals>gpe/   self-contained copies of the top-K designs' folders (URDF, palm.obj, spec, design)

    .venv_isaacsim/bin/python plot_figures/data/v15/ours_map_elites/niches/make_niches.py [--gen G] [--top 3] [--no-copy]
"""
from __future__ import annotations

import argparse, csv, json, shutil, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = next(p for p in HERE.parents if (p / ".git").exists())
sys.path[:0] = [str(R), str(R / "experiments/30nov_v15_seed")]
RUN = R / "debug_outputs/coevolve/v15/evo_xsec"
FEAS = R / "debug_outputs/coevolve/v15/evo_feasible_cells.json"

# plain-word decoding of every axis value (experiments/30nov_v15_seed/niches_v15.py, experiments/30nov_v15_plan/NOTES.md)
WORDS = {
    "identity": {"uniform": "all digits identical (one digit type)",
                 "modular": "a module of >= max(2, n/2) identical digits plus specialists (human-like)",
                 "mosaic": "no identical-digit module (mostly different digits)"},
    "spread": {"s60": "digits within 60 deg around the palm (narrow row)",
               "s120": "digits over 60-120 deg (human-like row + opposing thumb)",
               "s240": "digits over 120-240 deg (wide fan / opposed groups)",
               "s360": "digits over 240-360 deg (wrap-around, all round the palm)"},
    "prehension": {"curl": "curl: >= 80% of joints are flexion hinges (parallel to each digit's last joint)",
                   "balanced": "balanced: 50-80% flexion hinges (human-like)",
                   "steer": "steer: <= 50% flexion hinges (mostly abduction / twist joints)"},
    "size": {"tiny": "tiny: max rest reach < 120 mm from palm centre",
             "mid": "mid: max rest reach 120-175 mm (human-like)",
             "large": "large: max rest reach > 175 mm"},
    "base": {"kn1dof": "1-DOF bases (separate joints along each digit)",
             "knFA": "co-located 2-DOF knuckle: flexion then abduction",
             "knAF": "co-located 2-DOF knuckle: abduction then flexion"},
}
SHORT = {"uniform": "identical digits", "modular": "modular digits", "mosaic": "mosaic digits",
         "s60": "narrow row", "s120": "human-like spread", "s240": "wide fan", "s360": "wrap-around",
         "curl": "curl joints", "balanced": "balanced joints", "steer": "steering joints",
         "tiny": "tiny", "mid": "mid-size", "large": "large",
         "kn1dof": "1-DOF bases", "knFA": "FA knuckles", "knAF": "AF knuckles"}
# commercial hands' cells, measured from their URDFs on 30 Nov (experiments/30nov_v15_plan/analysis/niche_space_v15.json)
COMMERCIAL = {"wuji2": "f5_modular_s120_balanced_mid_kn1dof", "leap": "f4_modular_s120_balanced_large_kn1dof",
              "allegro": "f4_modular_s120_balanced_large_kn1dof", "dex3": "f3_modular_s240_curl_mid_kn1dof",
              "tesollo": "f5_modular_s120_balanced_mid_kn1dof", "xhand": "f5_modular_s120_curl_mid_kn1dof",
              "shadow": "f5_modular_s60_balanced_mid_knAF", "sharpa": "f5_modular_s60_balanced_mid_knFA"}


def parse_cell(c: str) -> dict:
    f, i, s, p, z, b = c.split("_")
    return dict(fingers=int(f[1:]), identity=i, spread=s, prehension=p, size=z, base=b)


def short_label(c: str) -> str:
    a = parse_cell(c)
    return f"{a['fingers']} fingers, " + ", ".join(SHORT[a[k]] for k in ("identity", "spread", "prehension", "size", "base"))


def latest_gen() -> int:
    return max(int(p.name[4:]) for p in RUN.glob("gen_*") if (p / "policy.pth").exists() and (p / "labels.json").exists())


def load(G: int):
    lab, lgen, spec = {}, {}, {}
    for g in range(G + 1):
        gd = RUN / f"gen_{g:04d}"
        for h in json.load(open(gd / "manifest.json"))["hands"]:
            spec.setdefault(h["id"], h["spec"])
        if (gd / "labels.json").exists():
            for i, v in json.load(open(gd / "labels.json")).items():
                lab[i] = v; lgen[i] = g
    arch = json.load(open(RUN / f"gen_{G:04d}/archive.json"))
    return lab, lgen, spec, arch


def status(best):
    return "empty" if best is None else "strong" if best >= 10 else "competent" if best >= 1 else "not_competent"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int, default=None); ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--no-copy", action="store_true"); a = ap.parse_args()
    G = latest_gen() if a.gen is None else a.gen
    print("generation", G)
    lab, lgen, spec, arch = load(G)
    reg = json.load(open(RUN / "designs.json"))
    from hand_sampler.grammar import v3
    v3.configure("v10")
    import niches_v15
    feas = set(json.load(open(FEAS))["cells"])
    cells = niches_v15.all_cells()
    ranked = {c: sorted((i for i in arch.get(c, []) if i in lab), key=lambda i: (-lab[i][0], -lab[i][1], i)) for c in cells}
    mot = {}

    def info(i):
        if i not in mot:
            sp = json.load(open(R / reg[i]["spec"]))
            ft = niches_v15.features(v3.hand_from_dict(reg[i]["design"]))
            mot[i] = dict(motors=len(sp["hand_joint_names"]), n_fingers=len(sp["fingertip_body_names"]),
                          spread_deg=round(ft["spread_deg"], 1), hinge_share=round(ft["hinge_share"], 3),
                          reach_mm=round(ft["reach_mm"], 1), digit_partition="-".join(map(str, ft["partition"])))
        return mot[i]

    def folder(c, k, i):
        return f"urdfs/{c}/rank{k}_{i}_{lab[i][0]:.1f}gpe"

    rows, mrows = [], []
    for c in cells:
        ax = parse_cell(c); r = ranked[c]; best = lab[r[0]][0] if r else None
        row = dict(cell=c, feasible=c in feas, status="infeasible" if c not in feas else status(best), label=short_label(c),
                   fingers=ax["fingers"])
        for k in ("identity", "spread", "prehension", "size", "base"):
            row[k] = ax[k]; row[k + "_words"] = WORDS[k][ax[k]]
        row.update(n_members=len(arch.get(c, [])), n_labelled=len(r),
                   n_competent=sum(lab[i][0] >= 1 for i in r),
                   commercial_hands_here="+".join(h for h, cc in COMMERCIAL.items() if cc == c))
        for k in range(a.top):
            p = "best" if k == 0 else f"rank{k + 1}"
            if k < len(r):
                i = r[k]; inf = info(i)
                row.update({f"{p}_id": i, f"{p}_goals_per_episode": round(lab[i][0], 3), f"{p}_episodes": lab[i][1],
                            f"{p}_label_gen": lgen[i]})
                if k == 0:
                    row.update(best_born=reg[i]["born"], best_parent=reg[i]["parent"], best_operator=reg[i]["operator"],
                               **{f"best_{q}": v for q, v in inf.items()})
                else:
                    row.update({f"{p}_motors": inf["motors"]})
                row[f"{p}_urdf"] = f"{folder(c, k + 1, i)}/{Path(reg[i]['spec']).name.replace('.spec.json', '.urdf')}"
            else:
                row.update({f"{p}_id": "", f"{p}_goals_per_episode": "", f"{p}_episodes": "", f"{p}_label_gen": "", f"{p}_urdf": ""})
                if k == 0:
                    row.update(best_born="", best_parent="", best_operator="", best_motors="", best_n_fingers="", best_spread_deg="",
                               best_hinge_share="", best_reach_mm="", best_digit_partition="")
                else:
                    row[f"{p}_motors"] = ""
        rows.append(row)
        for k, i in enumerate(r):
            mrows.append(dict(cell=c, rank=k + 1, id=i, goals_per_episode=round(lab[i][0], 4), episodes=lab[i][1],
                              label_gen=lgen[i], born=reg[i]["born"], operator=reg[i]["operator"], spec=reg[i]["spec"]))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / f"niches_gen{G}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with open(HERE / f"members_gen{G}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mrows[0])); w.writeheader(); w.writerows(mrows)
    st = defaultdict(int)
    for r in rows:
        st[r["status"]] += 1
    summary = dict(generation=G, cells_total=len(cells), feasible=len(feas), occupied=sum(r["n_labelled"] > 0 for r in rows),
                   **{f"cells_{k}": v for k, v in st.items()}, archive_members=len(mrows),
                   label_gen_of_best={})
    lg = defaultdict(int)
    for r in rows:
        if r.get("best_id"):
            lg[r["best_label_gen"]] += 1
    summary["label_gen_of_best"] = dict(sorted(lg.items()))
    summary["cells_ge_1_goal"] = st["competent"] + st["strong"]; summary["cells_ge_10_goals"] = st["strong"]
    summary["status_key"] = "strong >= 10 goals/ep; competent 1-10; not_competent < 1 (best member)"
    (HERE / f"summary_gen{G}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    if a.no_copy:
        return
    out = HERE / "urdfs"
    if out.exists():
        shutil.rmtree(out)                     # a fresh copy per run: folder names carry the scores
    n = 0
    for c in cells:
        for k, i in enumerate(ranked[c][: a.top]):
            shutil.copytree((R / reg[i]["spec"]).parent, HERE / folder(c, k + 1, i)); n += 1
    (out / "GENERATION.txt").write_text(f"v15/evo_xsec gen {G}: top {a.top} archive members per cell by most recent goals/ep\n")
    print("copied", n, "design folders ->", out)


if __name__ == "__main__":
    main()
