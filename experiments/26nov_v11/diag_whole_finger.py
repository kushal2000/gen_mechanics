"""Whole-finger version (28 Nov 2026): each finger as the polyline joint -> joint -> fingertip pad, its closest point to the
pen's surface minus LINK_HALF (the 20 mm links' half width), against the fingertip-only distance.

How far each fingertip stays from the pen while it is carried (28 Nov 2026) -- to set a termination rule "any fingertip
further than D from the pen ends the episode" and to count how many of a hand's fingers a policy actually uses.

The env as the run trained it (its own config), its gen-G policy (sampled actions), a template scene of: the run's best
trained design for each finger count, --replicas and --seeds, --envs per hand, --steps steps. Every step while the pen
is lifted (lowest point > --lift m above the table): each real fingertip's distance to the pen's SURFACE (the pen as a
segment along its long axis, minus half its diameter). Reports per hand:
  share of lifted time each finger is beyond 2 / 3 / 4 / 5 cm,
  share of lifted time ANY finger has been beyond D for >= --grace consecutive steps (what the rule would end),
  fingers used per episode: fingertips within --touch m of the surface at least once while lifted.

    .venv_isaacsim/bin/python experiments/26nov_v11/diag_finger_distance.py --run debug_outputs/coevolve/v11/k5_margin --gen 17
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
D_CM = (2, 3, 4, 5)
W_CM = (1, 2, 5, 10)
LINK_HALF = 0.01


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--gen", type=int, required=True)
    ap.add_argument("--replicas", nargs="*", default=["wuji2", "leap"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--envs", type=int, default=32, help="envs per hand")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--lift", type=float, default=0.02)
    ap.add_argument("--touch", type=float, default=0.01)
    ap.add_argument("--grace", type=int, default=15, help="consecutive steps beyond D before the rule would end it")
    ap.add_argument("--out", default="")
    ap.add_argument("--policy-path", default="", help="a checkpoint in place of the run's gen-G policy")
    ap.add_argument("--train-dir", default="", help="training run dir whose .hydra config builds the env")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    run = (REPO / a.run).resolve()
    campaign = run.parent.name
    reg = json.loads((run / "designs.json").read_text())
    lab = json.loads((run / f"gen_{a.gen:04d}/labels.json").read_text())
    hands, best = [], {}
    for i in sorted(lab, key=lambda i: -lab[i][0]):
        n = len(reg[i]["design"]["fingers"])
        if n not in best and reg[i].get("spec"):
            best[n] = i
    for n in sorted(best):
        i = best[n]
        hands.append({"id": i, "spec": reg[i]["spec"], "kind": f"own {n}f", "label": round(lab[i][0], 2)})
    cd = REPO / "debug_outputs/coevolve" / campaign
    for r in a.replicas:
        sp = next((cd / "commercial_snapped").glob(f"{r}_*/*.spec.json"))
        hands.append({"id": sp.parent.name, "spec": str(sp.relative_to(REPO)), "kind": "replica", "label": None})
    if a.seeds:
        sys.path.insert(0, str(REPO / "experiments/25nov_v10"))
        import transfer_monitor as tm
        for sp in tm.hand_sets("v10")["seed"][:a.seeds]:
            p = Path(sp) if Path(sp).is_absolute() else REPO / sp
            hands.append({"id": p.parent.name, "spec": str(p.relative_to(REPO)), "kind": "seed", "label": None})
    grid = json.loads((run / f"gen_{a.gen:04d}/manifest.json").read_text())["grid"]
    tmpd = Path(tempfile.mkdtemp())
    man = tmpd / "manifest.json"
    man.write_text(json.dumps({"generation": a.gen, "grid": grid,
                               "hands": [{"id": h["id"], "spec": h["spec"]} for h in hands]}))   # envs are spread over them

    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    app = AppLauncher(la).app  # noqa: F841
    import numpy as np
    import torch
    import yaml
    from omegaconf import OmegaConf
    from isaaclab.utils.math import quat_apply
    import isaacsimenvs  # noqa: F401
    from coevolution.eval.rl_player import RlPlayer
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg

    S = json.loads((run / "state.json").read_text())
    tr = Path(a.train_dir) if a.train_dir else Path(S["train_runs"][str(a.gen)])
    tr = tr if tr.is_absolute() else REPO / tr
    full = OmegaConf.to_container(OmegaConf.load(next(tr.rglob(".hydra/config.yaml"))), resolve=True)
    env_d = full["env"]
    for k in ("observation_space", "state_space", "action_space"):
        env_d.pop(k, None)
    ref = f"multi:template:{man}"
    cfg = InHandOlympicsEnvCfg()
    cfg.from_dict(env_d)
    cfg.hand.robot_spec = ref
    cfg.scene.num_envs = len(hands) * a.envs
    cfg.reset.stagger_initial_episodes = False
    cfg.reset.table_safe = True
    cfg.log.group_stats = cfg.log.design_stats = False
    cfg.seed = 7400
    env = InHandOlympicsEnv(cfg)
    obs, _ = env.reset()
    ag = full["agent"]
    ag["params"]["config"]["multi_gpu"] = False
    ag["params"]["network"]["robot_spec"] = ref
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({"train": ag}, f)
    player = RlPlayer(obs["policy"].shape[-1], env.action_space.shape[-1], f.name, str(REPO / a.policy_path) if a.policy_path else str(run / f"gen_{a.gen:04d}/policy.pth"),
                      device=env.device, sapg_expl_coef=0.0, num_envs=env.num_envs)
    obs, _ = env.reset()
    N = env.num_envs
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    from isaacsimenvs.common.robots.multi_hand import slot_link
    hs = env.hand_set
    J = hs.n_joints
    link_ids = env.robot.find_bodies([slot_link(k) for k in range(J)], preserve_order=True)[0]
    Fs = hs.n_tips
    MAXJ = 6
    chain = torch.full((len(hs.specs), Fs, MAXJ), -1, dtype=torch.long)      # (H, F slot, j) -> joint slot
    for h, sp in enumerate(hs.specs):
        for fi, joints in enumerate(finger_layout(sp).fingers):
            fs = hs.finger_slots[h][fi]
            for jj, jn in enumerate(joints[:MAXJ]):
                chain[h, fs, jj] = hs.joint_slots[h][jn]
    chain = chain.to(env.device)
    hand_of = env.hand_of_env.long()
    valid = env.tip_valid.bool() if hasattr(env, "tip_valid") else torch.ones(N, env.fingertips().shape[1], dtype=torch.bool, device=env.device)
    F = valid.shape[1]
    half_len, rad = cfg.pen.length / 2, cfg.pen.diameter / 2
    far_steps = {d: torch.zeros(N, F, device=env.device) for d in D_CM}
    run_len = {d: torch.zeros(N, F, device=env.device) for d in D_CM}
    rule_hit = {d: torch.zeros(N, device=env.device) for d in D_CM}
    lifted_steps = torch.zeros(N, device=env.device)
    wfar = {w: torch.zeros(N, F, device=env.device) for w in W_CM}
    wsum = torch.zeros(N, F, device=env.device)
    touched = torch.zeros(N, F, dtype=torch.bool, device=env.device)
    used_per_ep = [[] for _ in range(len(hands))]
    any_lift_ep = torch.zeros(N, dtype=torch.bool, device=env.device)
    ex = torch.tensor([1.0, 0.0, 0.0], device=env.device)
    for _ in range(a.steps):
        with torch.no_grad():
            act = player.get_normalized_action(obs["policy"], deterministic_actions=False)
        obs, _, term, trunc, _ = env.step(act)
        pos, quat = env.pen_pose()
        tips = env.fingertips()
        axis = quat_apply(quat, ex.expand(N, 3))
        rel = tips - pos.unsqueeze(1)
        t = (rel * axis.unsqueeze(1)).sum(-1).clamp(-half_len, half_len)
        dist = (rel - t.unsqueeze(-1) * axis.unsqueeze(1)).norm(dim=-1) - rad
        dist = dist.clamp(min=0.0)
        P = env.robot.data.body_pos_w[:, link_ids] - env.scene.env_origins.unsqueeze(1)      # (N, J, 3)
        ch = chain[hand_of]                                                                    # (N, F, MAXJ)
        pts = torch.where((ch >= 0).unsqueeze(-1), P[torch.arange(N, device=env.device)[:, None, None], ch.clamp(min=0)],
                          tips.unsqueeze(2).expand(-1, -1, ch.shape[2], -1))                    # pad = the tip
        poly = torch.cat([pts, tips.unsqueeze(2)], dim=2)                                      # (N, F, MAXJ+1, 3)
        u = torch.linspace(0, 1, 6, device=env.device)
        segs = poly[:, :, :-1, None, :] * (1 - u)[:, None] + poly[:, :, 1:, None, :] * u[:, None]   # (N,F,S,6,3)
        segs = segs.reshape(N, segs.shape[1], -1, 3)
        r2 = segs - pos[:, None, None, :]
        t2 = (r2 * axis[:, None, None, :]).sum(-1).clamp(-half_len, half_len)
        dw = ((r2 - t2.unsqueeze(-1) * axis[:, None, None, :]).norm(dim=-1) - rad - LINK_HALF).clamp(min=0.0).amin(-1)
        wdist = torch.minimum(dw, dist)                                                         # (N, F)
        lifted = env.pen_lowest_height() > a.lift
        L = lifted.unsqueeze(1) & valid
        lifted_steps += lifted.float()
        for w in W_CM:
            wfar[w] += (L & (wdist > w / 100)).float()
        wsum += torch.where(L, wdist, torch.zeros_like(wdist))
        any_lift_ep |= lifted
        touched |= L & (dist < a.touch)
        for d in D_CM:
            far = L & (dist > d / 100)
            far_steps[d] += far.float()
            run_len[d] = torch.where(far, run_len[d] + 1, torch.zeros_like(run_len[d]))
            rule_hit[d] += (lifted & (run_len[d] >= a.grace).any(1)).float()
        done = term | trunc
        for e in done.nonzero().flatten().tolist():
            if any_lift_ep[e]:
                used_per_ep[hand_of[e].item()].append((int(touched[e].sum()), int(valid[e].sum())))
        touched[done] = False
        any_lift_ep[done] = False
        for d in D_CM:
            run_len[d][done] = 0
    for e in range(N):                                        # episodes still running at the end
        if any_lift_ep[e]:
            used_per_ep[hand_of[e].item()].append((int(touched[e].sum()), int(valid[e].sum())))
    res = []
    for h, hd in enumerate(hands):
        m = hand_of == h
        ls = float(lifted_steps[m].sum())
        nf = int(valid[m][0].sum())
        row = {**hd, "fingers": nf, "lifted_share": ls / (float(m.sum()) * a.steps)}
        if ls > 0:
            for d in D_CM:
                per_f = (far_steps[d][m].sum(0) / ls)[:F][valid[m][0]].cpu().numpy()
                row[f"finger_beyond_{d}cm"] = [round(float(x), 2) for x in per_f]
                row[f"rule_{d}cm"] = round(float(rule_hit[d][m].sum()) / ls, 3)
            for w in W_CM:
                row[f"whole_beyond_{w}cm"] = [round(float(x), 2) for x in (wfar[w][m].sum(0) / ls)[:F][valid[m][0]].cpu().numpy()]
            row["whole_mean_cm"] = [round(float(x) * 100, 1) for x in (wsum[m].sum(0) / ls)[:F][valid[m][0]].cpu().numpy()]
        u = used_per_ep[h]
        row["episodes_lifted"] = len(u)
        row["fingers_used_mean"] = round(float(np.mean([x[0] for x in u])), 2) if u else None
        row["fingers_used_dist"] = {k: v for k, v in sorted(__import__("collections").Counter(x[0] for x in u).items())}
        res.append(row)
        print(f"[fingers] {hd['kind']:9s} {hd['id']:38s} {nf}f lifted {row['lifted_share']:.0%} "
              f"used {row['fingers_used_mean']} of {nf} over {len(u)} ep; "
              + " ".join(f"rule{d}cm {row.get(f'rule_{d}cm', '-')}" for d in D_CM)
              + f"; tip beyond 3 cm {row.get('finger_beyond_3cm')}; whole-finger mean cm {row.get('whole_mean_cm')}; whole beyond 5 cm {row.get('whole_beyond_5cm')}; whole beyond 10 cm {row.get('whole_beyond_10cm')}", flush=True)
    out = Path(a.out or REPO / f"experiments/26nov_v11/results/whole_finger_{campaign}_{run.name}_g{a.gen}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"[fingers] wrote {out}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
