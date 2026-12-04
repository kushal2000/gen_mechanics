"""Fig. 5 zero-shot transfer data (4 Dec 2026): every cal2 zero-shot eval of the v15/v16 co-evolution runs on the 8
calibrated commercial hands -> plain CSVs in plot_figures/data/zero_shot_transfer/zero_shot/.

Sources (read-only):
  debug_outputs/recentre_03dec/cal2/by_gen/results*.json        the by-generation sweeps (+ the _orderrev/_ordershuf repeats)
  plot_figures/data/zero_shot_transfer/zero_shot/raw_evals/results*.json   Fig. 5 repeats (EVAL_fig5_* jobs)

A "sample" is one evaluation of one policy in one scene. The evaluator's --seed has no effect and the same hands in the
same order give bit-identical numbers, so independent repeats come from a different HAND ORDER (or a different position
in the policy list of one process, which advances the RNG). The hand order is read from the JSON key order; exact
duplicates (same policy, hand order, position and hand with identical goals and s.e.m.) are dropped.

Outputs:
  per_hand.csv            long format, one row per (method, generation, hand, sample)
  mean_by_generation.csv  per (method, generation): 8-hand mean per sample, then mean / sd over samples
  headline.csv            per method at its headline generation: per-hand mean / sd over samples (+ an "ALL" row)
Re-run any time more evals land:  python3 plot_figures/data/zero_shot_transfer/_build/build_zero_shot.py   (repo root)"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
OUT = R / "plot_figures/data/zero_shot_transfer/zero_shot"
SOURCES = sorted((R / "debug_outputs/recentre_03dec/cal2/by_gen").glob("results*.json")) + \
    sorted((OUT / "raw_evals").glob("results*.json"))
CAL = "debug_outputs/recentre_03dec/cal2/"
HANDS = [("wuji", "wuji2_gkc2"), ("allegro", "allegro_gkc2"), ("leap", "leap_gkc2"), ("xhand", "xhand_gkc2"),
         ("tesollo", "tesollo_gkc2"), ("dex3", "dex3_gkc2"), ("shadow", "shadow_gkc2"), ("sharpa", "sharpa_mcpaa_gkc2")]
SPEC2HAND = {f"{CAL}{s}.spec.json": h for h, s in HANDS}
BASE_ORDER = [h for h, _ in HANDS]
SHUF_ORDER = ["leap", "sharpa", "wuji", "dex3", "allegro", "shadow", "xhand", "tesollo"]
METHODS = {  # run -> (method key, label)
    "v15/evo_xsec": ("ours", "Ours (v15 MAP-Elites)"),
    "v15/noevo_xsec": ("hod", "House of Dextra (no evolution)"),
    "v15/noniche_greedy": ("greedy", "CoEvolve-greedy (no MAP-Elites)"),
    "v15/evo_xsec_lp": ("lp", "MAP-Elites, learning-progress selection (ablation)"),
    "v16/evo_shell_motor": ("v16", "v16 MAP-Elites (+ finger-shell randomisation)"),
}
BASELINE_FINAL_GEN = 19     # HoD and greedy were run to gen 19; ours is compared there (matched budget) and at its latest


def order_name(hands: list) -> str:
    if hands == BASE_ORDER:
        return "base"
    if hands == BASE_ORDER[::-1]:
        return "orderrev"
    if hands == SHUF_ORDER:
        return "ordershuf"
    for k in range(1, 8):
        if hands == BASE_ORDER[k:] + BASE_ORDER[:k]:
            return f"orderrot{k}"
    return "order_" + "-".join(hands)


def load_rows() -> list[dict]:
    rows, seen = [], set()
    for f in SOURCES:
        d = json.loads(f.read_text())
        hands = [SPEC2HAND[s] for s in d if s in SPEC2HAND]
        if len(hands) != 8:
            continue
        oname = order_name(hands)
        for spec, v in d.items():
            if spec not in SPEC2HAND:
                continue
            for pos, (label, m) in enumerate(v["policies"].items()):
                run, g = label.split(":")[0], label.split(":")[1]
                if run not in METHODS or not g.isdigit():
                    continue
                key = (label, oname, pos, spec, round(m["goals_per_episode"], 6), round(m["goals_sem"], 6))
                if key in seen:                   # a bit-identical rerun of the same scene (same order + position): not a new sample
                    continue
                seen.add(key)
                rows.append({
                    "method": METHODS[run][0], "method_label": METHODS[run][1], "run": run, "generation": int(g),
                    "hand": SPEC2HAND[spec], "hand_spec": spec,
                    "sample": f"{oname}" + (f"/pos{pos}" if pos else ""), "hand_order": oname, "policy_position": pos,
                    "goals_per_episode": m["goals_per_episode"], "goals_sem": m["goals_sem"],
                    "share_with_goal": m["share_with_goal"], "max_goals": m.get("max_goals"),
                    "pen_lift_max_mm": m.get("pen_lift_max_mm"), "share_lifted_2cm": m.get("share_lifted_2cm"),
                    "envs": m["envs"], "source_file": str(f.relative_to(R))})
    # the same (policy, sample) can appear in two files (e.g. v16 g23 in results_v16_g23 and results_others_g23, both
    # base order but different policy positions) -- those are distinct samples, so they stay; disambiguate the name
    cnt = defaultdict(set)
    for r in rows:
        cnt[(r["run"], r["generation"], r["sample"])].add(r["source_file"])
    for r in rows:
        if len(cnt[(r["run"], r["generation"], r["sample"])]) > 1:
            r["sample"] += "@" + Path(r["source_file"]).stem
    rows.sort(key=lambda r: (list(METHODS).index(r["run"]), r["generation"], r["sample"], BASE_ORDER.index(r["hand"])))
    return rows


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{path.relative_to(R)}: {len(rows)} rows")


def fmt(x):
    return round(float(x), 4) if x is not None and np.isfinite(x) else ""


def main():
    rows = load_rows()
    write(OUT / "per_hand.csv", rows)
    # per (run, gen, sample): 8-hand mean (complete samples only)
    S = defaultdict(dict)
    for r in rows:
        S[(r["run"], r["generation"], r["sample"])][r["hand"]] = r
    gen = defaultdict(list)
    for (run, g, s), hs in S.items():
        if len(hs) == 8:
            gen[(run, g)].append((s, hs))
    mbg = []
    for (run, g), samples in sorted(gen.items(), key=lambda kv: (list(METHODS).index(kv[0][0]), kv[0][1])):
        means = np.array([np.mean([h["goals_per_episode"] for h in hs.values()]) for _, hs in samples])
        share = np.array([np.mean([h["share_with_goal"] for h in hs.values()]) for _, hs in samples])
        # per-hand mean over samples; sd_across_hands describes how different the hands are, never use it as an error bar
        ph = np.array([np.mean([hs[h]["goals_per_episode"] for _, hs in samples]) for h in BASE_ORDER])
        mbg.append({"method": METHODS[run][0], "method_label": METHODS[run][1], "run": run, "generation": g,
                    "n_samples": len(samples), "mean_goals_8hands": fmt(means.mean()),
                    "sd_over_samples": fmt(means.std(ddof=1)) if len(means) > 1 else "",
                    "sd_across_hands": fmt(ph.std(ddof=1)),   # hand-to-hand variation (hands differ by design): NOT uncertainty
                    "median_hand_goals": fmt(np.median(ph)), "min_hand_goals": fmt(ph.min()),
                    "mean_share_with_goal": fmt(share.mean()), "samples": ";".join(s for s, _ in samples)})
    write(OUT / "mean_by_generation.csv", mbg)
    # headline: each method at its headline generation(s)
    latest = {run: max((g for (r, g) in gen if r == run), default=None) for run in METHODS}
    heads = [("ours", "v15/evo_xsec", BASELINE_FINAL_GEN, "matched budget (gen 19 = baselines' final generation)"),
             ("ours", "v15/evo_xsec", latest["v15/evo_xsec"], "ours, latest evaluated generation"),
             ("hod", "v15/noevo_xsec", BASELINE_FINAL_GEN, "final generation"),
             ("greedy", "v15/noniche_greedy", BASELINE_FINAL_GEN, "final generation"),
             ("lp", "v15/evo_xsec_lp", latest["v15/evo_xsec_lp"], "latest evaluated generation (extra column)"),
             ("v16", "v16/evo_shell_motor", latest["v16/evo_shell_motor"], "latest evaluated generation (extra column)")]
    hl, seen = [], set()
    for m, run, g, role in heads:
        if g is None or (run, g) in seen or (run, g) not in gen:
            continue
        seen.add((run, g)); samples = gen[(run, g)]
        for h in BASE_ORDER + ["ALL"]:
            if h == "ALL":
                v = np.array([np.mean([x["goals_per_episode"] for x in hs.values()]) for _, hs in samples])
                sh = np.array([np.mean([x["share_with_goal"] for x in hs.values()]) for _, hs in samples])
            else:
                v = np.array([hs[h]["goals_per_episode"] for _, hs in samples])
                sh = np.array([hs[h]["share_with_goal"] for _, hs in samples])
            hl.append({"method": m, "method_label": METHODS[run][1], "run": run, "generation": g, "role": role,
                       "hand": h, "n_samples": len(v), "goals_mean": fmt(v.mean()),
                       "goals_sd": fmt(v.std(ddof=1)) if len(v) > 1 else "",
                       "goals_min": fmt(v.min()), "goals_max": fmt(v.max()), "share_with_goal_mean": fmt(sh.mean()),
                       "envs_per_sample": samples[0][1][BASE_ORDER[0]]["envs"],
                       "samples": ";".join(s for s, _ in samples)})
    # 3-generation windows: checkpoint-to-checkpoint swings (ours 1.2 -> 1.9 -> 1.35 over gens 22-24) are far larger
    # than the eval noise, so also report each method averaged over its last 3 generations (per-generation sample
    # means, then mean / sd over the 3 generations). generation = "G0-G2", n_samples = number of generations.
    for m, run, g1, role in [("ours", "v15/evo_xsec", BASELINE_FINAL_GEN, "3-gen window ending at the matched-budget gen"),
                             ("ours", "v15/evo_xsec", latest["v15/evo_xsec"], "3-gen window ending at ours' latest"),
                             ("hod", "v15/noevo_xsec", BASELINE_FINAL_GEN, "3-gen window ending at the final gen"),
                             ("greedy", "v15/noniche_greedy", BASELINE_FINAL_GEN, "3-gen window ending at the final gen"),
                             ("lp", "v15/evo_xsec_lp", latest["v15/evo_xsec_lp"], "3-gen window ending at the latest"),
                             ("v16", "v16/evo_shell_motor", latest["v16/evo_shell_motor"], "3-gen window ending at the latest")]:
        gs = [g for g in range(g1 - 2, g1 + 1) if (run, g) in gen] if g1 is not None else []
        if len(gs) < 3 or any(r["run"] == run and r["generation"] == f"{gs[0]}-{gs[-1]}" for r in hl):
            continue
        for h in BASE_ORDER + ["ALL"]:
            per_g, per_s = [], []
            for g in gs:
                if h == "ALL":
                    v = [np.mean([x["goals_per_episode"] for x in hs.values()]) for _, hs in gen[(run, g)]]
                    s = [np.mean([x["share_with_goal"] for x in hs.values()]) for _, hs in gen[(run, g)]]
                else:
                    v = [hs[h]["goals_per_episode"] for _, hs in gen[(run, g)]]
                    s = [hs[h]["share_with_goal"] for _, hs in gen[(run, g)]]
                per_g.append(np.mean(v)); per_s.append(np.mean(s))
            per_g = np.array(per_g)
            hl.append({"method": m, "method_label": METHODS[run][1], "run": run, "generation": f"{gs[0]}-{gs[-1]}",
                       "role": role, "hand": h, "n_samples": len(gs), "goals_mean": fmt(per_g.mean()),
                       "goals_sd": fmt(per_g.std(ddof=1)), "goals_min": fmt(per_g.min()), "goals_max": fmt(per_g.max()),
                       "share_with_goal_mean": fmt(np.mean(per_s)), "envs_per_sample": 300,
                       "samples": "generations " + ",".join(map(str, gs))})
    write(OUT / "headline.csv", hl)
    for r in hl:
        if r["hand"] == "ALL":
            print(f"  {r['method']:6s} g{str(r['generation']):<6s} {r['goals_mean']:.3f} +- {r['goals_sd'] or 0:.3f}  (n={r['n_samples']}) {r['role']}")


if __name__ == "__main__":
    main()
