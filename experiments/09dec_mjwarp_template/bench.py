"""Throughput of the MuJoCo Warp template, and what switching hands costs. README.md: Results.

    cd <repo> && PYTHONPATH=$PWD <python with mujoco_warp> experiments/09dec_mjwarp_template/bench.py

Per world count and solver setting, env steps per second of one 60 Hz control step (4 substeps of 1/240 s, a CUDA
graph, the equivalence commands written each step) for
    template-100   the template, the 100 grammar hands dealt round-robin
    template-1     the template, one hand (coarse_s0_000) in every world
    own-1          that hand's own topology (no ghost links, joints or unused slots), replicated
and, on template-100: a reset of every world onto other hands, and of 10% of them (row gather + reset_data + forward,
the last two as CUDA graphs), and the row gather alone;
building the batched model from scratch (put_model + make_data + graph capture: what a new palm mesh costs, since the
mesh table is shared); compiling one new hand into the bank (CPU compile + put_model).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import mujoco_warp as mjw
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from grammar_set import grammar_set  # noqa: E402
from mj_template import HandBank, SceneCfg, Sim, TemplateSim, compile_hand, single_ctrl_tables  # noqa: E402

SETTINGS = {
    # the checks' setting: MuJoCo's solver defaults (Newton stops early once converged)
    "accurate": dict(iterations=100, ls_iterations=50),
    # a training setting: few Newton iterations
    "fast": dict(iterations=10, ls_iterations=20),
}


def sync():
    torch.cuda.synchronize()


def timed(fn, n):
    sync()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    sync()
    return (time.perf_counter() - t) / n


def throughput(sim, ctrl_fn, steps):
    for _ in range(10):
        sim.step(ctrl_fn())
    dt = timed(lambda: sim.step(ctrl_fn()), steps)
    return sim.nworld / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nworld", type=int, nargs="+", default=[4096, 8192, 16384, 24576])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--out", default=str(HERE / "results" / "bench.json"))
    args = ap.parse_args()
    names, robots, _ = grammar_set()
    gpu = torch.cuda.get_device_name()
    res = {"gpu": gpu, "rows": []}
    for setting in args.settings:
        cfg = dataclasses.replace(SceneCfg(), **SETTINGS[setting])
        bank = HandBank(names, robots, cfg)
        own = compile_hand(names[0], robots[0], cfg)
        real, rank = single_ctrl_tables(own)
        for nw in args.nworld:
            row = {"setting": setting, "nworld": nw}
            every = torch.ones(nw, dtype=torch.bool, device="cuda")
            sim = TemplateSim(bank, nw)
            hands = torch.arange(nw, device="cuda") % len(bank)
            sim.reset(every, hands)
            row["template-100"] = throughput(sim, sim.ctrl_now, args.steps)
            g = torch.Generator(device="cuda").manual_seed(0)
            new = torch.randint(0, len(bank), (nw,), device="cuda", generator=g)
            row["switch_all_ms"] = 1e3 * timed(lambda: sim.reset(every, new), 10)
            tenth = torch.rand(nw, device="cuda", generator=g) < 0.1
            row["switch_10pct_ms"] = 1e3 * timed(lambda: sim.reset(tenth, new), 10)
            idx = tenth.nonzero().squeeze(1)

            def rows_only():
                for f, view in sim.views.items():
                    view[idx] = bank.rows[f][new[idx]]
            row["switch_10pct_rows_only_ms"] = 1e3 * timed(rows_only, 10)
            sim.reset(every, torch.zeros(nw, dtype=torch.long, device="cuda"))
            row["template-1"] = throughput(sim, sim.ctrl_now, args.steps)
            del sim
            torch.cuda.empty_cache()
            t = time.perf_counter()
            sim = TemplateSim(bank, nw)
            sync()
            row["build_batched_model_s"] = time.perf_counter() - t
            del sim
            ref = Sim(own.model, nw, cfg)
            ref.reset_state(every)
            row["own-1"] = throughput(ref, lambda: ref.sinusoid_ctrl(real, rank), args.steps)
            del ref
            torch.cuda.empty_cache()
            print(f"{setting:8s} {nw:6d} worlds: env steps/s template-100 {row['template-100']:9.0f}, template-1 "
                  f"{row['template-1']:9.0f}, own-1 {row['own-1']:9.0f}; switch all {row['switch_all_ms']:.1f} ms, "
                  f"10% {row['switch_10pct_ms']:.1f} ms (rows alone {row['switch_10pct_rows_only_ms']:.2f} ms); "
                  f"build {row['build_batched_model_s']:.1f} s", flush=True)
            res["rows"].append(row)
        t = time.perf_counter()
        for n, r in zip(names[:10], robots[:10]):
            hm = compile_hand(n, r, cfg, bank.caps, bank.meshes)
            mjw.put_model(hm.model)
        sync()
        res[f"add_hand_ms_{setting}"] = 1e3 * (time.perf_counter() - t) / 10
        print(f"{setting}: adding one hand to the bank (compile + put_model) {res[f'add_hand_ms_{setting}']:.0f} ms")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
