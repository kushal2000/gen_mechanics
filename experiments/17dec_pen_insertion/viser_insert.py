"""Play the v16 policy ZERO-SHOT on pen_insert (the 0.5 mm square slot), one chosen design, in viser (17 Dec 2026;
adapted from experiments/05nov_noevolution/viser_play_design.py, which is unchanged).

    .venv_isaacsim/bin/python experiments/17dec_pen_insertion/viser_insert.py [--port 8099] [--envs 16] [--gen 49]
    then open http://<this node>:<port> (or ssh -L <port>:<node>:<port> <login host> -> http://localhost:<port>)

Designs: the 30 of debug_outputs/17dec_pen_insertion/designs (v16 gen 49's Pareto frontier first, then random elites),
labelled with fingers / motors and v16's own pen_repose training score. "load this design" starts a fresh sim (a Kit
child, this file with --worker) of only that design: the plain env (all-fingers gate off), the generation's training
env / observations, task pen_insert -- exactly as experiments/17dec_pen_insertion/zero_shot_insert.py evaluates.
PhysX: the env's default, or Play2Perfect's contact settings (applies at the next load). The policy (any v16 generation)
swaps in place. Actions are sampled from the SAPG leader unless "deterministic". "pen_repose one-hot" shows the policy
the task slot it was trained on instead of pen_insert's (slot 6, never seen in training).

Drawn: the hand in joint-kind colours (flexion blue, abduction red, roll green, palm grey), the box pen (red tip), the
goal ghost (pre-insert A / inserted B), and the socket from its actual geometry and pose -- the square slot, or (peg
"round") the mjfit round hole's floor + wedges and the round peg on the pen's tip end. Counted since the last change:
goals per episode, insertions (episodes that reached B), how episodes ended.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from multiprocessing.connection import Client, Listener

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO), str(REPO / "experiments/05nov_noevolution")]
SPEEDS = {"real time": 1.0, "0.25x": 0.25, "2x": 2.0, "as fast as possible": 0.0}
REASONS = ("max_successes", "timeout", "dropped", "fell", "away", "off_course")
FRAME_PERIOD_S = 1.0 / 30.0
CLEARANCES = ("0.5", "1", "2", "3", "5", "10")
PRE_TOLS = ("30 (env)", "10", "5")


def generations() -> dict[str, int]:
    import common as C
    S = json.loads((C.RUN / "state.json").read_text())
    gens = sorted((int(g) for g in S.get("train_runs", {}) if (C.RUN / f"gen_{int(g):04d}/policy.pth").exists()),
                  reverse=True)
    return {f"gen {g}": g for g in gens}


def designs() -> list[dict]:
    import common as C
    rows = list(csv.DictReader(open(C.DESIGNS.with_name("designs.csv"))))
    for r in rows:
        r["label"] = (f"{'frontier' if r['set'] == 'frontier' else 'random'} · {r['fingers']} fingers / {r['motors']} motors"
                      f" · repose {float(r['repose_goals_train']):.1f} · {r['id'].rsplit('_', 1)[-1]}")
    return rows


# --- the Kit child ------------------------------------------------------------------------------------------------
def worker(args) -> None:
    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    a, _ = lp.parse_known_args([])
    a.headless = True
    app = AppLauncher(a).app  # noqa: F841
    conn = Client((args.host, args.wport), authkey=bytes.fromhex(args.authkey))
    try:
        _work(args, conn)
    except Exception:
        import traceback
        try:
            conn.send({"kind": "error", "text": traceback.format_exc()})
        except Exception:
            pass
    os._exit(0)


def _pose7(pos, quat) -> list[float]:
    return [*pos.tolist(), *quat.tolist()]


def _work(args, conn) -> None:
    import torch
    import common as C
    import isaacsimenvs  # noqa: F401
    from hand_sampler.grammar.visual_colours import colour_urdf_text
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.tasks import TASK_NAMES
    from smoke_insert import P2P_PHYSX

    plan = json.loads(pathlib.Path(args.plan).read_text())    # {"gen", "manifest", "spec", "physx"}
    ref = f"multi:template:{plan['manifest']}"
    cfg, full = C.make_cfg(int(plan["gen"]), ref, args.envs, "pen_insert", seed=0)
    if plan["physx"] == "p2p":
        for k, v in P2P_PHYSX.items():
            setattr(cfg.sim.physx, k, v)
    cfg.pen.keypoints = plan.get("keypoints", "axis")
    cfg.pen_insert.peg = plan.get("peg", "none")
    cfg.pen_insert.clearance = float(plan["clearance_mm"]) / 1000
    cfg.pen_insert.pre_insert_tolerance = None if plan["pre_tol_mm"] is None else float(plan["pre_tol_mm"]) / 1000
    conn.send({"kind": "status", "text": f"building the scene: {plan['id']} x {args.envs} env(s), physx {plan['physx']}, "
                                         f"clearance {plan['clearance_mm']} mm, pre-insert tolerance "
                                         f"{plan['pre_tol_mm'] or 'env (30)'} mm"})
    env = InHandOlympicsEnv(cfg)
    obs, _ = env.reset()
    task = env.tasks[0]
    n_act = env.action_space.shape[-1]
    players: dict[str, object] = {}

    def player(path: str):
        if path not in players:
            conn.send({"kind": "status", "text": f"loading {pathlib.Path(path).parent.name}/{pathlib.Path(path).name}"})
            players[path] = C.make_player(full, ref, path, obs["policy"].shape[-1], n_act, env.device, env.num_envs)
        return players[path]

    src = pathlib.Path(env.hand_urdf_paths[0])
    spec = json.loads((REPO / plan["spec"]).read_text())
    design = spec["design"] if isinstance(spec["design"], dict) else json.loads(spec["design"])
    drawn = src.with_name("hand_on_wrist_viser.urdf")
    text = colour_urdf_text(src.read_text(), design)
    if getattr(env.robot.hand_set.specs[0], "replace_cylinders_with_capsules", False):
        from isaacsimenvs.inhand_olympics.pose_viewer import _cylinders_as_capsules
        text = _cylinders_as_capsules(text)          # the sim's fingertips are capsules, not the URDF's cylinders
    drawn.write_text(text)
    native = env.task_onehot_index.clone()
    pc = cfg.pen_insert
    sx, sy, sz = cfg.table.size
    conn.send({"kind": "ready", "table": [sx, sy, sz, cfg.table.top_height], "pen": [cfg.pen.length, cfg.pen.diameter],
               "socket": {"half": cfg.pen.diameter / 2 + pc.clearance, "wall": pc.wall, "plate": pc.plate,
                          "depth": pc.depth, "peg": pc.peg, **_round_parts(cfg)},
               "urdf": str(drawn), "joints": env.robot.real_joint_names(0)})
    active, running, det, offset, speed = None, True, False, 0, 1.0
    finished: deque = deque(maxlen=5000)
    ends: dict[str, int] = {}
    last_end, steps, t_next, t_frame = "", 0, time.time(), 0.0
    policy_label = ""

    def restart():
        nonlocal obs, last_end, steps
        obs, _ = env.reset()
        finished.clear()
        ends.clear()
        last_end, steps = "", 0

    while True:
        while conn.poll():
            m = conn.recv()
            c = m["cmd"]
            if c == "quit":
                return
            if c == "run":
                running = bool(m["value"])
            elif c == "det":
                det = bool(m["value"])
                restart()
            elif c == "onehot":
                env.task_onehot_index[:] = TASK_NAMES.index("pen_repose") if m["value"] else native
                restart()
            elif c == "show":
                offset = min(int(m["offset"]), env.num_envs - 1)
            elif c == "speed":
                speed = float(m["value"])
            elif c == "reset":
                restart()
            elif c == "policy":
                try:
                    active, policy_label = player(m["path"]), m["label"]
                    conn.send({"kind": "status", "text": f"policy: {m['label']}"})
                except Exception as exc:
                    conn.send({"kind": "status", "text": f"**could not load** {m['label']}: {exc}"})
                restart()
        watch = offset
        if running and active is not None:
            with torch.no_grad():
                act = active.get_normalized_action(obs["policy"], deterministic_actions=det)
            obs, _, term, trunc, extras = env.step(act)
            steps += 1
            done = term | trunc
            if bool(done.any()):
                final = extras["episode_final"]
                for i in done.nonzero().flatten().tolist():
                    g = float(final["successes"][i])
                    finished.append(g)
                    why = next((r for r in REASONS if bool(final[f"done_{r}"][i])), "?")
                    why = "inserted" if why == "max_successes" else why
                    ends[why] = ends.get(why, 0) + 1
                    if i == watch:
                        last_end = f"{why} after {g:.0f} goals"
            if speed > 0:
                t_next += float(env.step_dt) / speed
                time.sleep(max(0.0, t_next - time.time()))
                t_next = max(t_next, time.time() - 0.1)
            else:
                t_next = time.time()
        else:
            time.sleep(0.02)
            t_next = time.time()
        now = time.time()
        if now - t_frame < FRAME_PERIOD_S:
            continue
        t_frame = now
        pos, quat = env.pen_pose()
        g = list(finished)
        n_ins = len(task.phases)
        stats = {"episodes": len(g), "goals": sum(g) / len(g) if g else None,
                 "pre": sum(x >= 1 for x in g) / len(g) if g else None,
                 "ins": sum(x >= n_ins for x in g) / len(g) if g else None, "ends": dict(ends)}
        q = env.robot.data.joint_pos[watch][env.robot.real_slots(watch)]
        so = env.socket.data.root_pos_w[watch] - env.scene.env_origins[watch]
        phase = "pre-insert (A)" if int(task.phase[watch]) == 0 else "insert (B)"
        conn.send({"kind": "frame", "q": q.tolist(), "pen": _pose7(pos[watch], quat[watch]),
                   "goal": _pose7(env.goal_pos[watch], env.goal_quat[watch]),
                   "socket": _pose7(so, env.socket.data.root_quat_w[watch]), "stats": stats,
                   "status": (f"env {watch} · goals **{int(env.successes[watch])}** · goal: **{phase}** · distance "
                              f"{float(env.goal_dist[watch]) * 1000:.0f} mm · "
                              f"{float(env.episode_length_buf[watch]) * env.step_dt:.1f} s into this goal"
                              + (f"  \nlast episode: {last_end}" if last_end else "")
                              + f"  \n{'running' if running and active is not None else 'paused'} · {steps} steps "
                                f"under {policy_label or 'no policy'}")})


# --- the page -----------------------------------------------------------------------------------------------------
def _round_parts(cfg) -> dict:
    """The round peg's and round socket's polygons (peg_geometry.round_geometry, as scene.py authors them)."""
    pc = cfg.pen_insert
    if pc.peg != "round":
        return {}
    from isaacsimenvs.inhand_olympics.peg_geometry import round_geometry
    g = round_geometry(cfg.pen.diameter, pc.peg_diameter, pc.clearance, pc.wall, pc.peg_max_error)
    return {"round_half": g["half"], "wedges": [w.tolist() for w in g["wedges"]], "peg_poly": g["peg"].tolist(),
            "peg_length": pc.peg_length, "n": g["n"]}


def _prism_mesh(poly, z0: float, z1: float):
    """A convex polygon's prism, triangulated: (vertices (2m, 3), faces) for viser."""
    import numpy as np
    poly = np.asarray(poly, dtype=float)
    m = len(poly)
    v = np.vstack([np.column_stack([poly, np.full(m, z0)]), np.column_stack([poly, np.full(m, z1)])])
    f = [[0, i + 1, i] for i in range(1, m - 1)] + [[m, m + i, m + i + 1] for i in range(1, m - 1)]
    for i in range(m):
        j = (i + 1) % m
        f += [[i, j, m + j], [i, m + j, m + i]]
    return v, np.asarray(f)


def _peg(server, name: str, s: dict, pen_length: float, opacity: float = 1.0):
    """The round peg on the pen's tip (+x) end, in the pen's frame (the prism's z along the pen's +x)."""
    v, f = _prism_mesh(s["peg_poly"], pen_length / 2, pen_length / 2 + s["peg_length"])
    return server.scene.add_mesh_simple(name, vertices=v[:, [2, 0, 1]], faces=f, color=(40, 40, 46), opacity=opacity)


def _socket(server, name: str, s: dict):
    """The socket as authored (scene.py _socket / _round_socket), origin at the floor's centre on the table top: the
    square slot's plate + four walls, or the round hole's floor + one wedge prism per hole edge."""
    if s.get("peg") == "round":
        node = server.scene.add_frame(name, show_axes=False)
        h, p = s["round_half"], s["plate"]
        server.scene.add_box(f"{name}/floor", dimensions=(2 * h, 2 * h, p), position=(0.0, 0.0, p / 2),
                             color=(64, 90, 140), opacity=0.8)
        for k, w in enumerate(s["wedges"]):
            v, f = _prism_mesh(w, p, p + s["peg_length"])
            server.scene.add_mesh_simple(f"{name}/wedge_{k:02d}", vertices=v, faces=f, color=(64, 90, 140), opacity=0.8)
        return node
    a, w, p, d = s["half"], s["wall"], s["plate"], s["depth"]
    h = p + d
    node = server.scene.add_frame(name, show_axes=False)
    boxes = {"plate": ((2 * a, 2 * a, p), (0.0, 0.0, p / 2)),
             "wall_px": ((w, 2 * a + 2 * w, h), (a + w / 2, 0.0, h / 2)),
             "wall_nx": ((w, 2 * a + 2 * w, h), (-(a + w / 2), 0.0, h / 2)),
             "wall_py": ((2 * a, w, h), (0.0, a + w / 2, h / 2)),
             "wall_ny": ((2 * a, w, h), (0.0, -(a + w / 2), h / 2))}
    for k, (dims, pos) in boxes.items():
        server.scene.add_box(f"{name}/{k}", dimensions=dims, position=pos, color=(64, 90, 140), opacity=0.8)
    return node


class Sim:
    """One Kit child holding one design; replaced whenever another design is loaded."""

    def __init__(self, envs: int, plan: dict):
        self.ready, self.frame, self.status, self.t_boot, self.conn = None, None, "Kit booting", time.time(), None
        self.plan_file = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(plan, self.plan_file)
        self.plan_file.close()
        authkey = secrets.token_bytes(16)
        self.listener = Listener(("127.0.0.1", 0), authkey=authkey)
        host, wport = self.listener.address
        self.proc = subprocess.Popen([sys.executable, __file__, "--worker", "--plan", self.plan_file.name,
                                      "--envs", str(envs), "--host", host, "--wport", str(wport),
                                      "--authkey", authkey.hex()],
                                     cwd=REPO, env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"})
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        try:
            self.conn = self.listener.accept()
        except OSError:
            pass

    def send(self, msg: dict) -> None:
        if self.conn is not None:
            try:
                self.conn.send(msg)
            except (BrokenPipeError, ConnectionResetError, EOFError, OSError):
                pass

    def messages(self) -> list[dict]:
        out = []
        if self.conn is None:
            return out
        try:
            while self.conn.poll():
                out.append(self.conn.recv())
        except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
            self.status, self.conn = "**the sim closed the connection**", None
        return out

    def close(self) -> None:
        self.send({"cmd": "quit"})
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        try:
            self.listener.close()
        except OSError:
            pass


def main(args) -> None:
    import signal

    import viser
    from viser.extras import ViserUrdf
    from viser_play_design import _pen, describe
    import common as C

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    gens = generations()
    first_gen = f"gen {args.gen}" if f"gen {args.gen}" in gens else next(iter(gens))
    rows = designs()
    labels = [r["label"] for r in rows]
    grid = json.loads(C.DESIGNS.read_text())["grid"]

    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")
    print(f"\n[viser-insert] open http://{socket.gethostname()}:{args.port}\n", flush=True)
    server.gui.add_markdown("**v16 zero-shot on pen insertion** (0.5 mm square slot, 5 cm deep; goals: pre-insert A, "
                            "inserted B; the episode ends at B)")
    with server.gui.add_folder("design (v16 gen 49: frontier, then random elites)"):
        g_hand = server.gui.add_dropdown("design", tuple(labels), initial_value=labels[0])
        g_physx = server.gui.add_dropdown("physx (at next load)", ("default", "p2p"), initial_value="default")
        g_clear = server.gui.add_dropdown("clearance per side, mm (at next load)", CLEARANCES, initial_value="0.5")
        g_ptol = server.gui.add_dropdown("pre-insert tolerance, mm (at next load)", PRE_TOLS, initial_value="30 (env)")
        g_kp = server.gui.add_dropdown("keypoints (at next load)", ("axis", "corners"), initial_value="axis")
        g_peg = server.gui.add_dropdown("peg (at next load)", ("none", "round"), initial_value=args.peg)
        b_load = server.gui.add_button("load this design (new sim)")
        md_design = server.gui.add_markdown("")
    with server.gui.add_folder("policy"):
        g_pol = server.gui.add_dropdown("v16 policy", tuple(gens), initial_value=first_gen)
        b_pol = server.gui.add_button("use this policy")
        g_oh = server.gui.add_checkbox("pen_repose one-hot (slot 4, as trained)", False)
    with server.gui.add_folder("play"):
        b_run = server.gui.add_button("pause / run")
        g_speed = server.gui.add_dropdown("speed", tuple(SPEEDS), initial_value="real time")
        g_det = server.gui.add_checkbox("deterministic (mean action)", False)
        g_env = server.gui.add_slider("which env", 0, max(args.envs - 1, 1), 1, 0)
        b_reset = server.gui.add_button("reset the env(s) and the statistics")
        md_boot = server.gui.add_markdown("")
    server.gui.add_markdown("flexion **blue**, abduction **red**, roll **green**, palm grey; pen blue with a red tip; "
                            "goal translucent; socket slate")
    md = server.gui.add_markdown("")
    md_stats = server.gui.add_markdown("")
    st = {"sim": None, "view": {}, "running": True, "design": None, "policy_label": None, "drawn": False}

    def chosen() -> dict:
        return rows[labels.index(str(g_hand.value))] if str(g_hand.value) in labels else rows[0]

    def send(msg: dict) -> None:
        if st["sim"] is not None:
            st["sim"].send(msg)

    def use_policy() -> None:
        g = gens[str(g_pol.value)]
        st["policy_label"] = f"v16 gen {g} policy"
        send({"cmd": "policy", "path": str(C.RUN / f"gen_{g:04d}/policy.pth"), "label": st["policy_label"]})

    def load_design() -> None:
        h = chosen()
        if st["sim"] is not None:
            md_boot.content = "closing the previous sim ..."
            st["sim"].close()
        if "urdf" in st["view"]:
            st["view"].pop("urdf").remove()
        st["drawn"] = False
        mf = tempfile.NamedTemporaryFile("w", suffix="_manifest.json", delete=False)
        json.dump({"generation": 49, "grid": grid, "hands": [{"id": h["id"], "spec": h["spec"]}]}, mf)
        mf.close()
        st["design"] = h
        md_design.content = f"**{h['id']}** ({h['label']}; cell {h['cell']})  \n" + describe(h["spec"])
        pt = str(g_ptol.value)
        st["sim"] = Sim(args.envs, {"gen": gens[str(g_pol.value)], "manifest": mf.name, "spec": h["spec"], "id": h["id"],
                                    "physx": str(g_physx.value), "clearance_mm": float(g_clear.value),
                                    "pre_tol_mm": None if pt.endswith("(env)") else float(pt), "keypoints": str(g_kp.value),
                                    "peg": str(g_peg.value)})
        st["setting"] = (f"peg {g_peg.value}, clearance {g_clear.value} mm, pre-insert tolerance {pt} mm, "
                         f"keypoints {g_kp.value}, "
                         f"physx {g_physx.value}")
        print(f"[viser-insert] new sim for {h['id']} ({st['setting']})", flush=True)

    @g_hand.on_update
    def _(_) -> None:
        h = chosen()
        cur = st["design"]
        md_design.content = (f"**{h['id']}** ({h['label']}; cell {h['cell']})  \n" + describe(h["spec"])
                             + ("" if cur and cur["id"] == h["id"] else "  \n_press **load this design** to play it_"))

    b_load.on_click(lambda _: load_design())
    b_pol.on_click(lambda _: use_policy())
    g_speed.on_update(lambda _: send({"cmd": "speed", "value": SPEEDS[str(g_speed.value)]}))
    g_det.on_update(lambda _: send({"cmd": "det", "value": bool(g_det.value)}))
    g_oh.on_update(lambda _: send({"cmd": "onehot", "value": bool(g_oh.value)}))
    g_env.on_update(lambda _: send({"cmd": "show", "offset": int(g_env.value)}))
    b_reset.on_click(lambda _: send({"cmd": "reset"}))

    @b_run.on_click
    def _(_) -> None:
        st["running"] = not st["running"]
        send({"cmd": "run", "value": st["running"]})

    def build_static(m: dict) -> None:
        if "socket" in st["view"]:                       # the socket's geometry follows the loaded clearance
            st["view"].pop("socket").remove()
        st["view"]["socket"] = _socket(server, f"/socket_{int(time.time() * 1000)}", m["socket"])
        for k in ("pen_peg", "goal_peg"):                # the peg follows the loaded setting too
            if k in st["view"]:
                st["view"].pop(k).remove()
        if m["socket"].get("peg") == "round":
            if "pen" not in st["view"]:
                st["view"]["pen"] = _pen(server, "/pen", *m["pen"])
                st["view"]["goal"] = _pen(server, "/goal", *m["pen"], opacity=0.35)
            st["view"]["pen_peg"] = _peg(server, "/pen/peg", m["socket"], m["pen"][0])
            st["view"]["goal_peg"] = _peg(server, "/goal/peg", m["socket"], m["pen"][0], opacity=0.35)
        if "table_drawn" in st:
            return
        st["table_drawn"] = True
        sx, sy, sz, top = m["table"]
        server.scene.add_box("/table", dimensions=(sx, sy, sz), color=(140, 107, 77), position=(0.0, 0.0, top - sz / 2))
        server.scene.add_frame("/base", position=(0.0, 0.0, top), show_axes=False)
        if "pen" not in st["view"]:
            st["view"]["pen"] = _pen(server, "/pen", *m["pen"])
            st["view"]["goal"] = _pen(server, "/goal", *m["pen"], opacity=0.35)

    def stats_md(s: dict) -> str:
        if not s["episodes"]:
            return f"**{st['policy_label'] or 'no policy'}**: no episode finished yet"
        e = ", ".join(f"{a} {b}" for a, b in sorted(s["ends"].items(), key=lambda kv: -kv[1]))
        return (f"**{st['policy_label']}**, since the last change: {s['episodes']} episodes, "
                f"**{s['goals']:.2f} goals / episode**, **insertions {100 * s['ins']:.0f}%** of episodes, "
                f"pre-insert reached {100 * s['pre']:.0f}%  \nended: {e}")

    load_design()
    try:
        while True:
            sim = st["sim"]
            for m in sim.messages():
                k = m["kind"]
                if k == "ready":
                    sim.ready = m
                    print(f"[viser-insert] sim ready after {time.time() - sim.t_boot:.0f} s", flush=True)
                    build_static(m)
                    v = st["view"]
                    v["urdf"] = ViserUrdf(server, pathlib.Path(m["urdf"]), root_node_name="/base/robot")
                    v["joints"] = m["joints"]
                    st["drawn"] = True
                    for msg in ({"cmd": "speed", "value": SPEEDS[str(g_speed.value)]},
                                {"cmd": "det", "value": bool(g_det.value)}, {"cmd": "onehot", "value": bool(g_oh.value)},
                                {"cmd": "show", "offset": int(g_env.value)}, {"cmd": "run", "value": st["running"]}):
                        sim.send(msg)
                    use_policy()
                elif k == "frame":
                    sim.frame = m
                elif k == "status":
                    sim.status = m["text"]
                    print(f"[viser-insert] {m['text']}", flush=True)
                elif k == "error":
                    sim.status = "**sim failed**\n\n```\n" + m["text"][-1500:] + "\n```"
                    print(m["text"], flush=True)
            md_boot.content = (f"sim: ready ({st['design']['id']})" if sim.ready else
                               f"sim: {sim.status} ({time.time() - sim.t_boot:.0f} s)")
            if sim.ready is None or not st["drawn"]:
                md.content = "waiting for the sim (about a minute)" if sim.ready is None else ""
                time.sleep(0.05)
                continue
            frame, v = sim.frame, st["view"]
            if frame is None:
                time.sleep(0.01)
                continue
            sim.frame = None
            v["urdf"].update_cfg(dict(zip(v["joints"], frame["q"])))
            for k in ("pen", "goal", "socket"):
                v[k].position, v[k].wxyz = tuple(frame[k][:3]), tuple(frame[k][3:])
            md.content = f"**{st['design']['id']}** ({st.get('setting', '')})  \n" + frame["status"]
            md_stats.content = stats_md(frame["stats"])
            if args.selftest and time.time() - sim.t_boot > args.selftest:
                print(frame["status"], "\n" + md_stats.content, flush=True)
                break
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        if st["sim"] is not None:
            st["sim"].close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--envs", type=int, default=16, help="envs of the chosen design (the statistics pool them)")
    ap.add_argument("--gen", type=int, default=49, help="the v16 generation whose policy plays first")
    ap.add_argument("--peg", choices=("none", "round"), default="none", help="the peg dropdown's first value")
    ap.add_argument("--selftest", type=float, default=0.0,
                    help="boot the first design, play this many seconds after launch, print the status, exit")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--plan", default="", help=argparse.SUPPRESS)
    ap.add_argument("--host", default="", help=argparse.SUPPRESS)
    ap.add_argument("--wport", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--authkey", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        worker(a)
    else:
        main(a)
