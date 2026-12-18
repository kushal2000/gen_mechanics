"""Does the MuJoCo Warp template simulate each hand as if it were compiled alone, and does switching hands at a partial
reset leave the other worlds alone? README.md: Results.

    cd <repo> && PYTHONPATH=$PWD <python with mujoco_warp> experiments/09dec_mjwarp_template/check.py

1. Audit: the 100 grammar hands compiled on one template; every Model field compared across them.
2. A batched TemplateSim, 2 worlds per sample hand (16 hands, 32 worlds): 60 control steps, then a partial reset of the
   even worlds onto OTHER hands, then 120 steps.
   - exact: after the partial reset every world's per-world rows are its hand's rows, and the odd worlds' rows and
     state (qpos, qvel, warm start) are bit for bit what they were before it
   - one step: from states of each hand's run ALONE (its template MjModel compiled by itself, one world), copied into
     the batched world, one control step in both. Teacher forcing: a trajectory comparison cannot separate a wrong
     model from chaos, since contact order in a batch varies run to run (README). Negative control: the same with
     another hand's rows in each world
   - trajectories: the switched worlds' 120 steps vs their hand alone, beside the batch's own run-to-run spread
3. Ghosts: each sample hand's template alone vs its own topology (no ghost links, joints or unused slots): one step
   (from the template's states, mapped by joint name) and 120-step trajectories (the Isaac equivalence table's metric).
Commands: equivalence.py's, 0.8 sin(0.15 t + 0.7 j) on the hand's j-th own joint over its range, wrist held.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from grammar_set import GRAMMAR, grammar_set  # noqa: E402
from mj_template import HandBank, SceneCfg, Sim, TemplateSim, compile_hand, index_of, single_ctrl_tables  # noqa: E402

J, B = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY
PRE, POST = 60, 120
FORCED = list(range(0, POST, 10))            # transitions k -> k+1 checked by teacher forcing
BUSIEST: list[tuple[int, int]] = []          # (contacts, constraint rows) of the busiest world, every recorded step


@dataclass
class Traj:
    qpos: np.ndarray        # [T + 1, nq]: after the reset, then after each control step
    qvel: np.ndarray
    qws: np.ndarray         # qacc_warmstart
    xpos: np.ndarray        # [T + 1, nbody, 3]
    ctrl: np.ndarray        # [T, nu]: the command of step k (state k -> k + 1)


def pick_sample(names, n=16):
    """coarse_s0_000 (cut, 6 fingers) and coarse_s0_026 (no cut, its 6th finger on the ghost section: the two hands of
    the Isaac equivalence table), then the first hand of each (fingers, cut) kind, round-robin, up to n."""
    info = {h["name"]: h for h in json.loads((GRAMMAR / "manifest.json").read_text())["hands"]}
    out = ["coarse_s0_000", "coarse_s0_026"]
    kinds = sorted({(info[x]["fingers"], info[x]["palm_cut"]) for x in names})
    while len(out) < n:
        before = len(out)
        for k in kinds:
            c = next((x for x in names if (info[x]["fingers"], info[x]["palm_cut"]) == k and x not in out), None)
            if c and len(out) < n:
                out.append(c)
        if len(out) == before:
            break
    return [names.index(x) for x in out], info


def run_alone(hm, cfg, steps=POST):
    sim = Sim(hm.model, 1, cfg)
    real, rank = single_ctrl_tables(hm)
    sim.reset_state(torch.ones(1, dtype=torch.bool, device="cuda"))
    rec = {k: [] for k in ("qpos", "qvel", "qws", "xpos", "ctrl")}

    def snap():
        q, v, w = sim.state()
        rec["qpos"].append(q[0].cpu().numpy())
        rec["qvel"].append(v[0].cpu().numpy())
        rec["qws"].append(w[0].cpu().numpy())
        rec["xpos"].append(sim.xpos[0].cpu().numpy())
        BUSIEST.append(sim.busiest())
    snap()
    for _ in range(steps):
        c = sim.sinusoid_ctrl(real, rank)
        rec["ctrl"].append(c[0].cpu().numpy())
        sim.step(c)
        snap()
    return sim, Traj(**{k: np.array(v) for k, v in rec.items()})


def forced_step(sim, worlds, qpos, qvel, qws, ctrl):
    """Put ``worlds`` in the given states, one control step (every world steps), their (qpos, qvel) after it."""
    idx = torch.as_tensor(worlds, device="cuda")
    t = lambda a: torch.as_tensor(np.asarray(a), device="cuda", dtype=torch.float32)  # noqa: E731
    sim.set_state(idx, t(qpos), t(qvel), t(qws))
    c = sim.ctrl.clone()
    c[idx] = t(ctrl)
    sim.step(c)
    return sim.qpos[idx].cpu().numpy(), sim.qvel[idx].cpu().numpy()


@dataclass
class Idx:
    """Where a hand's own joints, links and the object sit in one model's qpos / qvel / xpos."""
    q: np.ndarray
    v: np.ndarray
    body: np.ndarray
    obj: int

    @staticmethod
    def of(m, hm):
        jid = index_of(m, J, hm.real_joints)
        return Idx(m.jnt_qposadr[jid], m.jnt_dofadr[jid], np.array(index_of(m, B, hm.real_bodies)),
                   int(m.jnt_qposadr[mujoco.mj_name2id(m, J, "object")]))


def step_err(q1, v1, q2, v2, ix: Idx):
    return (float(np.abs(q1[..., ix.q] - q2[..., ix.q]).max()), float(np.abs(v1[..., ix.v] - v2[..., ix.v]).max()),
            float(np.abs(q1[..., ix.obj:ix.obj + 3] - q2[..., ix.obj:ix.obj + 3]).max()))


def traj_err(qa, xa, qb, xb, ix: Idx):
    dq = np.abs(qa[:, ix.q] - qb[:, ix.q])
    dx = np.linalg.norm(xa[:, ix.body] - xb[:, ix.body], axis=-1)
    do = np.linalg.norm(qa[:, ix.obj:ix.obj + 3] - qb[:, ix.obj:ix.obj + 3], axis=-1)
    return {"joint_max_rad": float(dq.max()), "joint_mean_rad": float(dq.mean()), "body_max_mm": float(dx.max() * 1e3),
            "body_mean_mm": float(dx.mean() * 1e3), "object_max_mm": float(do.max() * 1e3)}


def own_map(mt, mo):
    """qpos / dof indices of the joints both models have (wrist, the hand's own joints, the object): (template, own)."""
    qt, qo, vt, vo = [], [], [], []
    for j in range(mo.njnt):
        jt = mujoco.mj_name2id(mt, J, mujoco.mj_id2name(mo, J, j))
        nq, nv = (7, 6) if mo.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else (1, 1)
        qt += range(mt.jnt_qposadr[jt], mt.jnt_qposadr[jt] + nq)
        qo += range(mo.jnt_qposadr[j], mo.jnt_qposadr[j] + nq)
        vt += range(mt.jnt_dofadr[jt], mt.jnt_dofadr[jt] + nv)
        vo += range(mo.jnt_dofadr[j], mo.jnt_dofadr[j] + nv)
    return np.array(qt), np.array(qo), np.array(vt), np.array(vo)


def summary(rows, keys):
    return {k: float(max(r[k] for r in rows)) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results" / "check.json"))
    args = ap.parse_args()
    cfg = SceneCfg()
    res = {}

    # 1. audit ------------------------------------------------------------------------------------------------------
    t = time.time()
    names, robots, grid = grammar_set()
    t_load = time.time() - t
    t = time.time()
    bank = HandBank(names, robots, cfg)
    t_bank = time.time() - t
    m0 = bank.hands[0].model
    res["audit"] = {"hands": len(bank), "fields_compared": bank.audit.n_fields, "per_world": bank.audit.per_world,
                    "shared_but_differ_ignored": bank.audit.ignored, "shared_but_differ": bank.audit.shared_bad,
                    "caps": bank.caps, "grid": str(grid), "nbody": m0.nbody, "njnt": m0.njnt, "nv": m0.nv,
                    "ngeom": m0.ngeom, "nmesh": m0.nmesh, "nu": m0.nu, "load_s": round(t_load, 1),
                    "bank_s": round(t_bank, 2)}
    print(f"1. audit: {len(bank)} hands on one template ({m0.nbody - 1} bodies, {m0.njnt} joints, {m0.ngeom} geoms, "
          f"{m0.nmesh} meshes), {bank.audit.n_fields} Model fields compared, {len(bank.audit.per_world)} differ, all "
          f"per-world: {bank.audit.per_world}; shared but differ: {bank.audit.shared_bad} (ignored: "
          f"{bank.audit.ignored}); bank built in {t_bank:.1f} s")

    # the sample, alone ---------------------------------------------------------------------------------------------
    sample, info = pick_sample(names)
    alone, alone2, own = {}, {}, {}
    for h in sample:
        hm = bank.hands[h]
        alone[h] = run_alone(hm, cfg)
        alone2[h] = run_alone(hm, cfg)[1]
        ho = compile_hand(hm.name, hm.robot, cfg)
        own[h] = (ho, *run_alone(ho, cfg))

    # 2. the batch ----------------------------------------------------------------------------------------------------
    S = torch.tensor(sample, device="cuda")
    W = 2 * len(sample)
    w = torch.arange(W, device="cuda")
    hands_a = S[w % len(sample)]
    switch = w % 2 == 0
    hands_b = torch.where(switch, S[(w % len(sample) + 7) % len(sample)], hands_a)
    sim = TemplateSim(bank, W)
    ix_t = {h: Idx.of(m0, bank.hands[h]) for h in sample}

    def batch_run(new_hands, record=True):
        sim.reset(torch.ones(W, dtype=torch.bool, device="cuda"), hands_a)
        for _ in range(PRE):
            sim.step(sim.ctrl_now())
        before = {f: v.clone() for f, v in sim.views.items()}, sim.state()
        sim.reset(switch, new_hands)
        after = {f: v.clone() for f, v in sim.views.items()}, sim.state()
        q, x = [sim.qpos.cpu().numpy().copy()], [sim.xpos.cpu().numpy().copy()]
        for _ in range(POST if record else 0):
            sim.step(sim.ctrl_now())
            q.append(sim.qpos.cpu().numpy().copy())
            x.append(sim.xpos.cpu().numpy().copy())
            BUSIEST.append(sim.busiest())
        return np.array(q).transpose(1, 0, 2), np.array(x).transpose(1, 0, 2, 3), before, after

    qA, xA, before, after = batch_run(hands_b)
    keep = ~switch
    rows_ok = all(torch.equal(after[0][f][i], bank.rows[f][int(hands_b[i])]) for f in sim.views for i in range(W))
    untouched_rows = all(torch.equal(before[0][f][keep], after[0][f][keep]) for f in sim.views)
    untouched_state = all(torch.equal(b[keep], a[keep]) for b, a in zip(before[1], after[1]))
    res["exact"] = {"rows_are_the_hands_rows": rows_ok, "untouched_rows_unchanged": untouched_rows,
                    "untouched_state_unchanged": untouched_state}
    print(f"2a. partial reset (16 of 32 worlds onto other hands): every world's rows == its hand's bank rows: "
          f"{rows_ok}; "
          f"untouched worlds' rows bit-identical: {untouched_rows}, their qpos/qvel/warm start bit-identical: "
          f"{untouched_state}")

    def forced_all(hands_rows, hands_state):
        """Each world has ``hands_rows``' rows, teacher-forced from ``hands_state``'s alone run. Max errors per
        world."""
        sim.reset(torch.ones(W, dtype=torch.bool, device="cuda"), hands_rows)
        errs = np.zeros((W, 3))
        for k in FORCED:
            tr = [alone[int(h)][1] for h in hands_state]
            q1, v1 = forced_step(sim, list(range(W)), [t_.qpos[k] for t_ in tr], [t_.qvel[k] for t_ in tr],
                                 [t_.qws[k] for t_ in tr], [t_.ctrl[k] for t_ in tr])
            for wi in range(W):
                tr_ = tr[wi]
                e = step_err(q1[wi], v1[wi], tr_.qpos[k + 1], tr_.qvel[k + 1], ix_t[int(hands_state[wi])])
                errs[wi] = np.maximum(errs[wi], e)
        return errs

    one = forced_all(hands_b, hands_b)
    wrong = forced_all(torch.roll(hands_b, 1), hands_b)
    floor = np.zeros(3)
    for h in sample:
        s1, tr = alone[h]
        for k in FORCED:
            q1, v1 = forced_step(s1, [0], tr.qpos[k][None], tr.qvel[k][None], tr.qws[k][None], tr.ctrl[k][None])
            floor = np.maximum(floor, step_err(q1[0], v1[0], tr.qpos[k + 1], tr.qvel[k + 1], ix_t[h]))
    lab = ("joint_rad", "joint_vel_rad_s", "object_m")
    res["one_step"] = {"batched_vs_alone": dict(zip(lab, one.max(0).tolist())),
                       "batched_vs_alone_switched_worlds": dict(zip(lab, one[switch.cpu().numpy()].max(0).tolist())),
                       "alone_rerun_floor": dict(zip(lab, floor.tolist())),
                       "negative_control_wrong_rows": dict(zip(lab, wrong.max(0).tolist())),
                       "negative_control_min_over_worlds": dict(zip(lab, wrong.min(0).tolist())),
                       "transitions_per_world": len(FORCED)}
    r = res["one_step"]
    print(f"2b. one step from the alone run's states ({len(FORCED)} per world, {W} worlds): max error joints "
          f"{r['batched_vs_alone']['joint_rad']:.1e} rad, joint velocities "
          f"{r['batched_vs_alone']['joint_vel_rad_s']:.1e} "
          f"rad/s, object {r['batched_vs_alone']['object_m']:.1e} m | the alone model rerun from the same states: "
          f"{floor[0]:.1e} rad, {floor[1]:.1e} rad/s | negative control (a neighbour's rows): "
          f"{wrong.max(0)[0]:.1e} rad "
          f"max, {wrong.min(0)[0]:.1e} rad in the least affected world, {wrong.max(0)[1]:.1e} rad/s")

    qB, xB, _, _ = batch_run(hands_b)
    sw, spread = [], []
    for wi in range(W):
        h = int(hands_b[wi])
        tr = alone[h][1]
        if switch[wi]:
            sw.append(traj_err(qA[wi], xA[wi], tr.qpos, tr.xpos, ix_t[h]) | {"hand": bank.hands[h].name})
        spread.append(traj_err(qA[wi], xA[wi], qB[wi], xB[wi], ix_t[h]) | {"hand": bank.hands[h].name})
    alone_spread = [traj_err(alone[h][1].qpos, alone[h][1].xpos, alone2[h].qpos, alone2[h].xpos, ix_t[h])
                    for h in sample]
    keys = ("joint_max_rad", "body_max_mm", "object_max_mm")
    res["trajectories"] = {"switched_vs_alone": summary(sw, keys), "batch_rerun_spread": summary(spread, keys),
                           "alone_rerun_spread": summary(alone_spread, keys),
                           "alone_reruns_bit_identical": sum(e["joint_max_rad"] == 0 for e in alone_spread),
                           "batch_reruns_bit_identical_worlds": sum(e["joint_max_rad"] == 0 for e in spread),
                           "switched_per_world": sw}
    r = res["trajectories"]
    print(f"2c. 2 s trajectories, max over worlds: switched worlds vs alone "
          f"{r['switched_vs_alone']['joint_max_rad']:.2f} "
          f"rad / {r['switched_vs_alone']['body_max_mm']:.0f} mm | the same batch run twice "
          f"{r['batch_rerun_spread']['joint_max_rad']:.2f} rad / {r['batch_rerun_spread']['body_max_mm']:.0f} mm "
          f"({r['batch_reruns_bit_identical_worlds']}/{W} worlds bit-identical) | alone run twice "
          f"{r['alone_rerun_spread']['joint_max_rad']:.2f} rad ({r['alone_reruns_bit_identical']}/{len(sample)} hands "
          f"bit-identical)")

    # 3. ghosts -------------------------------------------------------------------------------------------------------
    rows = []
    for h in sample:
        hm = bank.hands[h]
        ho, so, tro = own[h]
        sa, tra = alone[h]
        qt, qo, vt, vo = own_map(hm.model, ho.model)
        ix_o = Idx.of(ho.model, hm)
        act = mujoco.mjtObj.mjOBJ_ACTUATOR
        ct = np.array(index_of(hm.model, act, [mujoco.mj_id2name(ho.model, act, a) for a in range(ho.model.nu)]))
        st, per_k = np.zeros(3), []
        for k in FORCED:
            q1, v1 = forced_step(so, [0], tra.qpos[k][qt][None], tra.qvel[k][vt][None], tra.qws[k][vt][None],
                                 tra.ctrl[k][ct][None])
            n_own = int(so.nacon[0])
            forced_step(sa, [0], tra.qpos[k][None], tra.qvel[k][None], tra.qws[k][None], tra.ctrl[k][None])
            n_tmpl = int(sa.nacon[0])
            q2, v2 = np.zeros_like(tra.qpos[k + 1]), np.zeros_like(tra.qvel[k + 1])
            q2[qt], v2[vt] = tra.qpos[k + 1][qt], tra.qvel[k + 1][vt]
            qo1, vo1 = np.zeros_like(q2), np.zeros_like(v2)
            qo1[qt], vo1[vt] = q1[0][qo], v1[0][vo]
            e1 = step_err(qo1, vo1, q2, v2, ix_t[h])
            st = np.maximum(st, e1)
            per_k.append((k, e1[0], n_own, n_tmpl))
        tq = np.zeros((POST + 1, hm.model.nq))
        tq[:, qt] = tro.qpos[:, qo]
        tx = np.zeros((POST + 1, hm.model.nbody, 3))
        tx[:, ix_t[h].body] = tro.xpos[:, ix_o.body]
        e = traj_err(tra.qpos, tra.xpos, tq, tx, ix_t[h])
        e.update(hand=hm.name, fingers=info[hm.name]["fingers"], cut=info[hm.name]["palm_cut"],
                 joints=len(hm.real_joints), one_step_joint_rad=float(st[0]), one_step_vel_rad_s=float(st[1]),
                 one_step_median_rad=float(np.median([x[1] for x in per_k])),
                 one_step_outliers=[{"k": k, "joint_rad": float(er), "contacts_own": a, "contacts_template": b}
                                    for k, er, a, b in per_k if er > 1e-4])
        rows.append(e)
        out = "; ".join(f"k={o['k']} {o['joint_rad']:.0e} rad, contacts {o['contacts_own']} vs {o['contacts_template']}"
                        for o in e["one_step_outliers"])
        print(f"3. ghosts {hm.name} ({e['fingers']} fingers, cut {e['cut']}): one step max {st[0]:.1e} / median "
              f"{e['one_step_median_rad']:.1e} rad, {st[1]:.1e} rad/s"
              f"{' [above 1e-4: ' + out + ']' if out else ''}; 2 s: "
              f"joints max {e['joint_max_rad']:.3f} / mean {e['joint_mean_rad']:.4f} rad, links max "
              f"{e['body_max_mm']:.1f} / mean {e['body_mean_mm']:.2f} mm")
    res["ghosts_template_vs_own"] = rows

    res["busiest_world"] = {"contacts": max(c for c, _ in BUSIEST), "constraint_rows": max(e for _, e in BUSIEST),
                            "nconmax": sim.nconmax, "njmax": sim.njmax}
    assert sim.nconmax > res["busiest_world"]["contacts"] and sim.njmax > res["busiest_world"]["constraint_rows"]
    print("busiest world:", res["busiest_world"])
    res["sample"] = [bank.hands[h].name for h in sample]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
