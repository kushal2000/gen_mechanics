"""Performance vs simplicity for one generation's population (2 Dec 2026, the user's request): every trained design's
own goals / episode (training label) against its motor count (actuated joints; fewer = simpler), with the Pareto front
(the best goals / episode reachable with at most M motors). Default: v14 gen 30 (4,096 designs, v14's last trained gen).
    .venv_isaacsim/bin/python experiments/30nov_evals/plot_pareto_motors.py [run] [gen]"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps  # noqa: E402
RUN = sys.argv[1] if len(sys.argv) > 1 else "v14/k5_allf"
GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 30
GD = R / f"debug_outputs/coevolve/{RUN}/gen_{GEN:04d}"
FING = {2: "#BDD7E7", 3: "#6BAED6", 4: "#3182BD", 5: "#08519C", 6: "#08306B"}


def counts(h):
    s = json.load(open(R / h["spec"]))
    return h["id"], len(s["hand_joint_names"]), len(s["fingertip_body_names"])


def main():
    man = json.load(open(GD / "manifest.json"))["hands"]; lab = json.load(open(GD / "labels.json"))
    cache = GD / "motor_counts.json"
    if cache.exists():
        C = json.load(open(cache))
    else:
        with ThreadPoolExecutor(32) as ex:
            C = {i: [m, f] for i, m, f in ex.map(counts, man)}
        cache.write_text(json.dumps(C))
    ids = [h["id"] for h in man if h["id"] in lab and h["id"] in C]
    M = np.array([C[i][0] for i in ids]); F = np.array([C[i][1] for i in ids]); Y = np.array([lab[i][0] for i in ids])
    # Pareto front (maximise goals, minimise motors): designs nobody beats with <= motors and >= goals
    order = np.lexsort((-Y, M)); front, best = [], -1.0
    for k in order:
        if Y[k] > best:
            front.append(k); best = Y[k]
    front = np.array(front)
    print(f"{RUN} gen {GEN}: {len(ids)} designs, motors {M.min()}-{M.max()}")
    for k in front:
        print(f"  front: {M[k]:2d} motors, {F[k]} fingers, {Y[k]:5.1f} goals/ep  {ids[k]}")
    ps.configure(scale=1.0)
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH * 1.25, 2.8)); ps.style_axis(ax)
    rng = np.random.default_rng(0); jit = rng.uniform(-0.28, 0.28, len(M))
    for f in sorted(set(F)):
        s = F == f
        ax.scatter(M[s] + jit[s], Y[s], s=3, color=FING.get(f, "#999"), alpha=0.45, lw=0, label=f"{f} fingers", rasterized=True)
    fx, fy = M[front], Y[front]
    ax.step(np.r_[fx, M.max() + 0.5], np.r_[fy, fy[-1]], where="post", color=ps.COLORS["foil"], lw=1.4, zorder=3)
    ax.scatter(fx, fy, s=22, color=ps.COLORS["foil"], edgecolor="white", lw=0.6, zorder=4, label="Pareto front")
    for x, y, k in zip(fx, fy, front):
        ax.annotate(f"{F[k]}f", (x, y), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=5.5, color=ps.COLORS["foil"])
    # 2 Dec (the user): mark every finger count's best design, also when it is off the strict front (6 fingers)
    bests = [np.flatnonzero(F == f)[np.argmax(Y[F == f])] for f in sorted(set(F))]
    off = [k for k in bests if k not in set(front.tolist())]
    if off:
        ax.scatter(M[off], Y[off], s=60, marker="*", color=ps.COLORS["foil"], edgecolor="white", lw=0.5, zorder=4,
                   label="Best of its finger count (off the front)")
        for k in off:
            ax.annotate(f"{F[k]}f  {Y[k]:.1f}", (M[k], Y[k]), textcoords="offset points", xytext=(0, 6), ha="center",
                        fontsize=5.5, color=ps.COLORS["foil"])
            print(f"  best {F[k]}f off the front: {M[k]} motors, {Y[k]:.1f} goals/ep  {ids[k]}")
    # 2 Dec (the user): the 8 commercial hands, fine-tuned from the co-evolved policy (v14 gen 10, fresh critic), each
    # hand's own single-hand run at its latest point (1.4-3.8 B steps; experiments/30nov_wuji/finetune_numbers_2dec.json)
    FT = json.load(open(R / "experiments/30nov_wuji/finetune_numbers_2dec.json"))
    NM = {"wuji": "Wuji", "allegro": "Allegro", "leap": "LEAP", "xhand": "XHand", "dex3": "Dex3", "tesollo": "Tesollo",
          "shadow": "Shadow", "sharpa": "SHARPA"}
    LAB = {"wuji": (-0.25, -9, "right"), "tesollo": (0.25, -9, "left"), "allegro": (-0.25, -9, "right"), "leap": (0.25, -9, "left"),
           "shadow": (-0.25, -9, "right"), "sharpa": (0.25, -9, "left"), "xhand": (0, -9, "center"), "dex3": (0, -9, "center")}
    first = True
    for h, v in FT.items():
        dx, dy, ha = LAB[h]
        x, y = v["motors"] + dx, v["finetune"]["last"]
        ax.scatter([x], [y], s=26, marker="D", color=ps.COLORS["third"], edgecolor="white", lw=0.6, zorder=5,
                   label="Commercial hand, fine-tuned (latest, 1.4-3.8 B steps)" if first else None)
        ax.annotate(NM[h], (x, y), textcoords="offset points", xytext=(0, dy), ha=ha, va="top", fontsize=5.5, color=ps.COLORS["third"])
        first = False
    ax.set_xlabel("Motors (actuated joints)   ← simpler"); ax.set_ylabel("Own goals / episode")
    ax.set_xticks(range(int(M.min()) - int(M.min()) % 2, int(M.max()) + 1, 2)); ax.set_ylim(0, None)
    ax.set_title(f"{RUN.split('/')[0]} gen {GEN}: {len(ids):,} designs, performance vs simplicity", loc="left", fontsize=7.5)
    h, lb = ax.get_legend_handles_labels()
    leg = ps.bottom_legend(fig, h, lb, y=-0.02, ncol=4)
    for lh in (leg.legend_handles if leg is not None else []):
        lh.set_sizes([45 if lh.get_paths() and len(lh.get_paths()[0].vertices) > 8 else 16]); lh.set_alpha(1)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    ps.save_figure(fig, R / f"debug_outputs/coevolve/reports/pareto_motors_{RUN.split('/')[0]}_g{GEN}", formats=("png",))


if __name__ == "__main__":
    main()
