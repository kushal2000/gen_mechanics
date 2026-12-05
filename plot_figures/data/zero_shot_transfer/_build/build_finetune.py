"""Fig. 5 finetunability data (4 Dec 2026): single-hand training curves on each commercial hand, fine-tune vs scratch,
plus the 7-hand leave-one-out (LOO) training curves -> plot_figures/data/zero_shot_transfer/finetune/.

CAVEAT: "finetune" starts from v14 gen 10's policy with a FRESH critic (debug_outputs/wuji_single/ckpt/
v14_g10_freshcritic.pth, experiments/30nov_wuji/vendor_single.sub) -- NOT from ours (v15/evo_xsec). The hands are the
30 Nov calibration (<hand>_left_uniform_handonly_canoncmount; Shadow/SHARPA _canonmount, LEAP _canoncmount_abd30),
not the cal2 gkc2 set used for the zero-shot numbers.

Sources: wandb projects wuji_single_30nov + vendor_single_30nov (read through experiments/30nov_wuji/
plot_finetune_vs_scratch.runs(), imported read-only; it joins each run with its _cont continuation segments) and
vendor_loo_2dec (joined here with the same rule). Slurm state from squeue.

Outputs:
  finetune_curves.csv    hand, mode, steps_B, goals_per_episode  (mean of the logged points in 0.02 B bins)
  finetune_summary.csv   per hand x mode: steps to 1 / 10 / 30 goals/ep, goals/ep at 0.5 / 1 / 2 B, final
  loo_curves.csv         holdout, train_hand ('mean' = all 7), steps_B, goals_per_episode (0.02 B bins)
  run_status.csv         per run: last step, wandb state of the newest segment, matching slurm job (if queued)
    .venv_isaacsim/bin/python plot_figures/data/zero_shot_transfer/_build/build_finetune.py      (repo root)"""
import os
import csv, subprocess, sys
from pathlib import Path
import numpy as np

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
OUT = R / "plot_figures/data/zero_shot_transfer/finetune"
BIN = 0.02            # B steps
HANDS = ["wuji", "allegro", "leap", "xhand", "tesollo", "dex3", "shadow", "sharpa"]
LOO_KEY = {"wuji": "L5_wuji2", "allegro": "L4_allegro", "leap": "L4_leap", "xhand": "L5_xhand", "tesollo": "L5_tesollo",
           "dex3": "L3_dex3", "shadow": "L5_shadow", "sharpa": "L5_sharpa"}


def binned(x, y, w=BIN):
    b = np.floor(x / w).astype(int)
    ub = np.unique(b)
    return (ub + 0.5) * w, np.array([y[b == k].mean() for k in ub])


TARGET_B = float(os.environ.get("FT_MAX_B", 5.0))   # runs are meant to reach 5 B; FT_MAX_B=4 cuts every curve at 4 B (4 Dec, the user: "push results till 4B")
PLATEAU_WINDOW = 0.25   # B steps
PLATEAU_TOL = 2.0       # goals/ep


def plateau(x, y):
    """Carry-forward rule (4 Dec, the user): a run that ended before TARGET_B is held at its final value -- the mean of
    its last 2% of logged points, not the noisy last point -- only if it had plateaued: the mean over its last 0.25 B
    steps differs from the mean over the 0.25 B before that by at most max(2 goals/ep, 5% of the final value).
    Returns (plateaued, change, held value)."""
    hold = float(y[-max(1, int(round(0.02 * len(y)))):].mean())
    a = y[x >= x[-1] - PLATEAU_WINDOW]; b = y[(x >= x[-1] - 2 * PLATEAU_WINDOW) & (x < x[-1] - PLATEAU_WINDOW)]
    if len(a) < 5 or len(b) < 5:
        return False, float("nan"), hold
    d = float(a.mean() - b.mean())
    return bool(abs(d) <= max(PLATEAU_TOL, 0.05 * abs(a.mean()))), d, hold


def first_cross(x, y, thr):
    """First binned step at which the curve reaches thr (bins are already 0.02 B means, so single-episode spikes are
    averaged out); '' if never."""
    i = np.nonzero(y >= thr)[0]
    return round(float(x[i[0]]), 3) if len(i) else ""


def at(x, y, s):
    return round(float(np.interp(s, x, y)), 3) if x[-1] >= s else ""


def join(parts):
    """plot_finetune_vs_scratch.runs()'s segment rule: later segments win where they overlap; a resumed segment's first
    0.05 B steps are dropped (every env restarts, so its first finished episodes are short early terminations)."""
    parts.sort(key=lambda p: p[0][0]); xs, ys = [], []
    for k, (x, y) in enumerate(parts):
        if k:
            w = x >= x[0] + 0.05; x, y = x[w], y[w]
        if xs:
            keep = np.concatenate(xs) < x[0]
            X, Y = np.concatenate(xs)[keep], np.concatenate(ys)[keep]; xs, ys = [X], [Y]
        xs.append(x); ys.append(y)
    X, Y = np.concatenate(xs), np.concatenate(ys); o = np.argsort(X)
    return X[o], Y[o]


def loo_runs(api):
    seg, state = {}, {}
    for r in sorted(api.runs(f"{api.default_entity}/vendor_loo_2dec"), key=lambda r: r.created_at):
        hold = r.name.rsplit("_2026", 1)[0].replace("_cont", "").replace("loo_", "")
        state[hold] = (r.state, r.name)
        # episode_final/* and per_hand_* are logged in different wandb rows: fetch them separately
        h = r.history(keys=["global_step", "episode_final/successes"], samples=4000, pandas=True)
        if h is None or len(h) < 5:
            continue
        seg.setdefault(hold, []).append(h.dropna())
        for k in HANDS:                                  # one key per call: the per-hand keys share no row reliably
            if k == hold:
                continue
            ph = r.history(keys=["global_step", f"per_hand_successes/{LOO_KEY[k]}"], samples=4000, pandas=True)
            if ph is not None and len(ph) >= 5:
                seg[hold].append(ph.dropna())
    out = {}
    for hold, parts in seg.items():
        cols = sorted({c for p in parts for c in p.columns if c.startswith("per_hand_successes/") or c == "episode_final/successes"})
        out[hold] = {}
        for c in cols:
            P = [(p["global_step"].to_numpy() / 1e9, p[c].to_numpy()) for p in parts if c in p]
            P = [(x[np.isfinite(y)], y[np.isfinite(y)]) for x, y in P]
            P = [p for p in P if len(p[0])]
            if P:
                out[hold]["mean" if c == "episode_final/successes" else c.split("/")[1].split("_", 1)[1].replace("wuji2", "wuji")] = join(P)
    return out, state


def squeue():
    q = subprocess.run(["squeue", "-u", "kk837", "-h", "-o", "%i|%j|%T|%M|%R"], capture_output=True, text=True).stdout
    return {l.split("|")[1]: l.split("|") for l in q.splitlines()}


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{path.relative_to(R)}: {len(rows)} rows")


def main():
    sys.path.insert(0, str(R / "experiments/30nov_wuji"))
    argv, sys.argv = sys.argv, sys.argv[:1]          # the reader parses sys.argv at import
    import plot_finetune_vs_scratch as pf           # noqa: E402  (read-only reuse)
    sys.argv = argv
    import wandb
    api = wandb.Api(timeout=90)
    Rn = pf.runs()
    # newest wandb segment state per <hand>_<mode>
    wstate = {}
    for proj in ("wuji_single_30nov", "vendor_single_30nov"):
        for r in sorted(api.runs(f"{api.default_entity}/{proj}"), key=lambda r: r.created_at):
            wstate[r.name.rsplit("_2026", 1)[0].replace("_cont", "")] = (r.state, r.name)
    Q = squeue()
    curves, summ, status = [], [], []
    for h in HANDS:
        for m in ("finetune", "scratch"):
            k = f"{h}_{m}"
            if k not in Rn:
                continue
            x, y = Rn[k]
            keep = x <= TARGET_B + 1e-9                          # cut at FT_MAX_B
            x, y = x[keep], y[keep]
            bx, by = binned(x, y)
            curves += [{"hand": h, "mode": m, "steps_B": round(float(a), 3), "goals_per_episode": round(float(b), 3),
                        "extrapolated": False} for a, b in zip(bx, by)]
            # carry-forward to TARGET_B for runs that ended early AND plateaued (see plateau())
            plat, d_plat, hold = plateau(x, y)
            carried = bool(bx[-1] + BIN < TARGET_B and plat)
            if carried:
                ext = np.arange(bx[-1] + BIN, TARGET_B, BIN)
                curves += [{"hand": h, "mode": m, "steps_B": round(float(a), 3), "goals_per_episode": round(hold, 3),
                            "extrapolated": True} for a in ext]
            fin = x >= x[-1] - 0.05
            job = Q.get(f"{h}_{m}_5B")
            summ.append({"hand": h, "mode": m, "steps_to_1": first_cross(bx, by, 1), "steps_to_10": first_cross(bx, by, 10),
                         "steps_to_30": first_cross(bx, by, 30), "goals_at_0.5B": at(bx, by, 0.5), "goals_at_1B": at(bx, by, 1.0),
                         "goals_at_2B": at(bx, by, 2.0), "final_goals_last_0.05B": round(float(y[fin].mean()), 3),
                         "final_steps_B": round(float(x[-1]), 3), "still_running": bool(job and job[2] in ("RUNNING", "PENDING")),
                         "final_goals_last_2pct": round(hold, 3), "plateau_change_last_0.5B": round(d_plat, 3),
                         "plateaued": plat, "carried_forward_to_5B": carried})
            status.append({"run": k, "kind": "single_hand", "last_step_B": round(float(x[-1]), 3),
                           "wandb_newest_segment": wstate.get(k, ("", ""))[1], "wandb_state": wstate.get(k, ("", ""))[0],
                           "slurm_job": job[0] if job else "", "slurm_state": job[2] if job else "",
                           "slurm_elapsed": job[3] if job else ""})
    write(OUT / "finetune_curves.csv", curves)
    write(OUT / "finetune_summary.csv", summ)
    L, lstate = loo_runs(api)
    lc = []
    for hold in HANDS:
        for th, (x, y) in sorted(L.get(hold, {}).items()):
            bx, by = binned(x, y)
            lc += [{"holdout": hold, "train_hand": th, "steps_B": round(float(a), 3), "goals_per_episode": round(float(b), 3)}
                   for a, b in zip(bx, by)]
        jobs = [v for n, v in Q.items() if n in (f"LOO_{hold}", f"LOOr_{hold}", f"LOO_{hold}_fresh")]
        mx = L.get(hold, {}).get("mean")
        status.append({"run": f"loo_{hold}", "kind": "leave_one_out_7hand_scratch",
                       "last_step_B": round(float(mx[0][-1]), 3) if mx is not None else "",
                       "wandb_newest_segment": lstate.get(hold, ("", ""))[1], "wandb_state": lstate.get(hold, ("", ""))[0],
                       "slurm_job": ";".join(j[0] for j in jobs), "slurm_state": ";".join(f"{j[1]}:{j[2]}" for j in jobs),
                       "slurm_elapsed": ";".join(j[3] for j in jobs)})
    if lc:
        write(OUT / "loo_curves.csv", lc)
    write(OUT / "run_status.csv", status)
    for s in summ:
        print("  ", {k: s[k] for k in ("hand", "mode", "steps_to_1", "steps_to_30", "goals_at_1B", "final_goals_last_0.05B", "final_steps_B", "still_running")})


if __name__ == "__main__":
    main()
