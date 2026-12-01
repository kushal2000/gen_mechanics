"""Plan for the blog videos (24 Nov): the final policy (gen 11) of four arms, three sets per arm and task.

  best      the arm's own 3 best trained hands on the task (gen 11 training logs, last 25%, >= MIN_EP episodes)
  heldout   the same 4 held-out hands for every arm: the 3 with the highest score averaged over the four arms' gen-11
            policies (eval/<arm>_g11/<task>.json), and 1 drawn at random (seed 0); chosen without favouring an arm
  sharpa    SHARPA in the grammar's conventions: canon and canonclip (make_sharpa_canon.py)

    .venv_isaacsim/bin/python experiments/07nov_me_grids/video_plan.py > debug_outputs/me_grids/videos_blog/plan.json
"""
import json
from pathlib import Path

import numpy as np

CAMP = Path("debug_outputs/me_grids/campaign_ptn")
ARMS = ("mome", "mome_cap", "mome_cap_lp", "mean")
G, MIN_EP, FRACTION = 11, 5, 0.25


def best_hands(arm, T, k=3):
    run = json.loads((CAMP / arm / "state.json").read_text())["train_runs"][str(G)]
    d = next(Path(run).rglob("design_stats"))
    dumps = sorted(d.glob("step_*.npz"))
    use = dumps[-max(1, int(np.ceil(FRACTION * len(dumps)))):]
    cols = {c: np.concatenate([np.load(f)[c] for f in use]) for c in ("hand", "task", "goals")}
    specs = json.loads((d / "hands.json").read_text())
    H = len(specs)
    g, n = np.zeros((H, T)), np.zeros((H, T))
    idx = (cols["hand"].astype(int), cols["task"].astype(int))
    np.add.at(g, idx, cols["goals"]); np.add.at(n, idx, 1)
    rate = np.where(n >= MIN_EP, g / np.maximum(n, 1), -1)
    return {t: [(specs[h], float(rate[h, t])) for h in np.argsort(-rate[:, t])[:k]] for t in range(T)}


def main():
    tasks = json.loads((CAMP / "gen0/tasks.json").read_text())
    plan = []
    rng = np.random.default_rng(0)
    held = {}
    for t, task in enumerate(tasks):
        sc = {}
        for arm in ARMS:
            for spec, h in json.loads(Path(f"debug_outputs/me_grids/eval/{arm}_g{G}/{task}.json").read_text())["hands"].items():
                sc.setdefault(spec, []).append(h["goals_per_episode"])
        specs = sorted(sc)
        mean = np.array([np.mean(sc[s]) for s in specs])
        order = np.argsort(-mean)
        top = [specs[i] for i in order[:3]]
        rest = [s for s in specs if s not in top]
        held[task] = [(s, f"held-out, top {k + 1} of 375") for k, s in enumerate(top)] + \
                     [(rest[int(rng.integers(len(rest)))], "held-out, random")]
    for arm in ARMS:
        ckpt = str(CAMP / arm / f"gen_{G:04d}/policy.pth")
        run = json.loads((CAMP / arm / "state.json").read_text())["train_runs"][str(G)]
        best = best_hands(arm, len(tasks))
        for t, task in enumerate(tasks):
            plan.append({"name": f"{arm}__best", "arm": arm, "set": "best", "checkpoint": ckpt, "train_run": run, "task": task,
                         "hands": [{"label": f"own best {k + 1} ({r:.1f} goals/ep in training)", "spec": s}
                                   for k, (s, r) in enumerate(best[t])]})
            plan.append({"name": f"{arm}__heldout", "arm": arm, "set": "heldout", "checkpoint": ckpt, "train_run": run,
                         "task": task, "hands": [{"label": lab, "spec": s} for s, lab in held[task]]})
            plan.append({"name": f"{arm}__sharpa", "arm": arm, "set": "sharpa", "checkpoint": ckpt, "train_run": run,
                         "task": task, "hands": [{"label": "SHARPA (canon)", "spec": "sharpa_left_uniform_handonly_canon"},
                                                 {"label": "SHARPA (canon, clipped)", "spec": "sharpa_left_uniform_handonly_canonclip"}]})
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
