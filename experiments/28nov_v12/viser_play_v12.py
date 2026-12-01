"""Play a co-evolution run's policy (v12 / v13, 29 Nov 2026) in viser on: its best own design of each finger count
(2-6, from that generation's labels), the Wuji replica (in the grammar, never trained on) with grammar and with vendor
joint limits, the Wuji vendor hand as the
transfer monitor scores it (raw vendor URDF) and with canonical abduction signs (_canon). One env per sim by default.

    .venv_isaacsim/bin/python experiments/28nov_v12/viser_play_v12.py [--run debug_outputs/coevolve/v12/k5_allf]
        [--iteration 11] [--port 8099] [--envs 1]

    then open http://<this node>:<port> (or ssh -L <port>:<node>:<port> <login host> -> http://localhost:<port>)

Env exactly as that generation trained (its rank-0 .hydra config) except: the all-fingers gate is OFF (the plain task,
as every transfer eval scores it), table-safe resets on. v13 memory policies get the memory env. By default each episode starts at the rest pose (every finger joint at its default, 0, still; the trained reset draws
each joint over its whole range) and the sim holds at every episode start until "run" (or "step once"). Actions sampled from
the SAPG leader (exploration coefficient 0), as the evals do, unless "deterministic". Switching the policy's
generation swaps weights in place; switching the hand starts a new sim (~1 min). Adapted from
experiments/05nov_noevolution/viser_play_design.py.
"""
from __future__ import annotations

import argparse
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
STUDIES = REPO / "debug_outputs/noevolution/studies"
SPEEDS = {"real time": 1.0, "0.25x": 0.25, "2x": 2.0, "as fast as possible": 0.0}
REASONS = ("max_successes", "timeout", "dropped", "fell", "away", "off_course")
KIND = {(0, 0): "flex", (90, 0): "abd", (0, 90): "roll"}
FRAME_PERIOD_S = 1.0 / 30.0


# --- what there is to load ----------------------------------------------------------------------------------------
def iterations(run: pathlib.Path) -> dict[str, dict]:
    """"generation N" -> {gen dir, policy, training run dir}, for every generation with a kept policy, newest first."""
    out = {}
    tr = json.loads((run / "state.json").read_text())["train_runs"]
    for g in sorted(run.glob("gen_[0-9][0-9][0-9][0-9]"), reverse=True):
        n = str(int(g.name[4:]))
        if (g / "policy.pth").exists() and (g / "labels.json").exists() and n in tr:
            out[f"generation {n}"] = {"gen": g, "policy": g / "policy.pth", "train_run": REPO / tr[n]}
    return out


def hydra_cfg(train_run) -> pathlib.Path:
    d = pathlib.Path(train_run)
    return d / ".hydra/config.yaml" if (d / ".hydra/config.yaml").exists() else d / "rank_0/.hydra/config.yaml"


def is_grammar(spec: str) -> bool:
    p = REPO / spec
    return spec.endswith(".spec.json") and p.exists() and "design" in json.loads(p.read_text())


def population(gen: pathlib.Path) -> tuple[dict[str, list[dict]], dict]:
    """group -> hands: the generation's best trained design of each finger count 2..6 (by its own label, goals / episode
    over the last 25% of training) and the Wuji hands; and the grid."""
    run = gen.parent
    reg = json.loads((run / "designs.json").read_text())
    lab = json.loads((gen / "labels.json").read_text())
    man = json.loads((gen / "manifest.json").read_text())
    best = {}
    for i in sorted(lab, key=lambda i: -lab[i][0]):
        if i in reg and reg[i].get("spec"):
            n = len(reg[i]["design"]["fingers"])
            best.setdefault(n, {"id": i, "spec": reg[i]["spec"], "label": f"{n} fingers · {i} · own {lab[i][0]:.2f} goals/ep"})
    own = [best[n] for n in sorted(best) if 2 <= n <= 6]
    rep = sorted((run.parent / "commercial_snapped").glob("wuji2_*/*.spec.json"))
    wuji = []
    if rep:
        wuji.append({"id": rep[0].parent.name, "spec": str(rep[0].relative_to(REPO)), "label": "Wuji replica, grammar limits"})
    vl = sorted((run.parent / "commercial_snapped_vlimits").glob("wuji2_*/*.spec.json"))
    if vl:
        wuji.append({"id": vl[0].parent.name, "spec": str(vl[0].relative_to(REPO)), "label": "Wuji replica, vendor limits"})
    wuji.append({"id": "wuji2_vendor", "spec": "wuji2_left_uniform_handonly", "label": "Wuji vendor (raw URDF, as scored)"})
    if (REPO / "assets/urdf/unified_dynamics_commercial_hands/wuji2/wuji2_left_glim.spec.json").exists():
        wuji.append({"id": "wuji2_vendor_glim", "spec": "wuji2_left_uniform_handonly_glim",
                     "label": "Wuji vendor, grammar limits"})
    canon = "assets/urdf/unified_dynamics_commercial_hands/wuji2/wuji2_left_canon.spec.json"
    if (REPO / canon).exists():
        wuji.append({"id": "wuji2_vendor_canon", "spec": canon, "label": "Wuji vendor (canonical abduction signs)"})
    return {"own best designs (2-6 fingers)": own, "Wuji": wuji}, man["grid"]


def label(h: dict) -> str:
    return h["label"]


def describe(spec_rel: str) -> str:
    if not is_grammar(spec_rel):
        return f"registered robot `{spec_rel}` (its own URDF: no grammar design)"
    spec = json.loads((REPO / spec_rel).read_text())
    d = spec["design"] if isinstance(spec["design"], dict) else json.loads(spec["design"])
    lines = [f"{len(d['fingers'])} fingers, {sum(len(f['joints']) for f in d['fingers'])} motors"]
    def kind(axis, roll):                                 # joint kinds are relative to the finger's roll (v3.axis_for)
        az, el = axis
        if el == 90:
            return "roll"
        return {0: "flex", 90: "abd", 180: "-flex", 270: "-abd"}.get((az - roll) % 360, f"{list(axis)}")
    for i, f in enumerate(d["fingers"]):
        r = int(f.get("roll", 0))
        lines.append(f"- finger {i}: base ({f['y']}, {f['z']}) facing {f['facing']} tilt {f['tilt']}"
                     + (f" roll {r}" if r else "") + ": "
                     + ", ".join(f"{kind(j['axis'], r)} {j['length']}" for j in f["joints"]))
    return "  \n".join(lines)


# --- the Kit child ------------------------------------------------------------------------------------------------
def worker(args) -> None:
    sys.path.insert(0, str(REPO))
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
    import yaml
    from omegaconf import OmegaConf

    import isaacsimenvs  # noqa: F401
    from coevolution.eval.rl_player import RlPlayer
    from hand_sampler.grammar.visual_colours import colour_urdf_text
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    from isaacsimenvs.inhand_olympics.pose_viewer import _cylinders_as_capsules

    plan = json.loads(pathlib.Path(args.plan).read_text())    # {"train_run", "manifest", "spec", "policy", "label"}
    full = OmegaConf.to_container(OmegaConf.load(hydra_cfg(plan["train_run"])), resolve=True)
    env_d = full["env"]
    for k in ("observation_space", "state_space", "action_space"):
        env_d.pop(k, None)
    # a registered robot (vendor URDF, mesh colliders) cannot go on the template: same 6 x 5 finger grid, own articulation
    grammar = is_grammar(plan["spec"])
    ref = f"multi:template:{plan['manifest']}" if grammar else f"multi:finger:{plan['spec']}"
    cfg = InHandOlympicsEnvCfg()
    cfg.from_dict(env_d)
    cfg.hand.robot_spec = ref
    cfg.scene.num_envs = args.envs
    cfg.reset.stagger_initial_episodes = False
    cfg.reset.table_safe = True                                   # as the transfer evals
    cfg.log.group_stats = False
    cfg.log.design_stats = False
    cfg.seed = 0
    shown = plan["spec"].split("/")[-2] if plan["spec"].endswith(".spec.json") else plan["spec"]
    conn.send({"kind": "status", "text": f"building the scene: {shown} x {args.envs} env(s)"})
    EnvCls = InHandOlympicsEnv                                    # plain task: the all-fingers gate off, as scored
    if any(str(f).endswith("_hist") for f in cfg.obs.obs_list):  # v13 memory policies
        os.environ["ALLF_ON"] = "0"
        sys.path.insert(0, str(REPO / "experiments/29nov_v13"))
        import memory_env
        EnvCls = memory_env.MemoryAllFingersEnv
    env = EnvCls(cfg)
    obs, _ = env.reset()
    n_act = env.action_space.shape[-1]
    acfg = full["agent"]
    acfg["params"]["config"]["multi_gpu"] = False
    acfg["params"]["network"]["robot_spec"] = ref
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump({"train": acfg}, f)
    f.close()
    players: dict[str, object] = {}

    def player(path: str):
        if path not in players:
            conn.send({"kind": "status", "text": f"loading {pathlib.Path(path).parent.name}/{pathlib.Path(path).name}"})
            players[path] = RlPlayer(obs["policy"].shape[-1], n_act, f.name, path, device=env.device,
                                     sapg_expl_coef=0.0, num_envs=env.num_envs)
        return players[path]

    src = pathlib.Path(env.hand_urdf_paths[0])
    if grammar:
        spec = json.loads((REPO / plan["spec"]).read_text())
        design = spec["design"] if isinstance(spec["design"], dict) else json.loads(spec["design"])
        text = colour_urdf_text(src.read_text(), design)
    else:                                                # registered robot (vendor URDF): its own colours
        text = src.read_text()
    if getattr(env.hand_set.specs[0], "replace_cylinders_with_capsules", False):
        text = _cylinders_as_capsules(text)
    drawn = src.with_name("hand_on_wrist_viser.urdf")             # mesh paths in it are absolute
    drawn.write_text(text)
    trained_perturbed = env.task_perturbed.clone()
    sx, sy, sz = cfg.table.size
    conn.send({"kind": "ready", "table": [sx, sy, sz, cfg.table.top_height], "pen": [cfg.pen.length, cfg.pen.diameter],
               "urdf": str(drawn), "joints": env.robot.real_joint_names(0)})
    active, running, det, offset, speed = None, False, False, 0, 1.0
    trained_reset = (cfg.reset.finger_pos_fraction, cfg.reset.finger_vel)
    pause_at_start, step_once = True, False

    def set_rest(on: bool) -> None:                  # rest pose: every finger joint at its default (0), at rest
        env.cfg.reset.finger_pos_fraction, env.cfg.reset.finger_vel = (0.0, 0.0) if on else trained_reset
    finished: deque = deque(maxlen=5000)
    ends: dict[str, int] = {}
    last_end, steps, t_next, t_frame = "", 0, time.time(), 0.0
    policy_label = ""

    def restart():
        nonlocal obs, last_end, steps, running
        obs, _ = env.reset()
        finished.clear()
        ends.clear()
        last_end, steps = "", 0
        if pause_at_start:
            running = False
            conn.send({"kind": "paused"})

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
            elif c == "show":
                offset = min(int(m["offset"]), env.num_envs - 1)
            elif c == "speed":
                speed = float(m["value"])
            elif c == "pushes":
                env.task_perturbed[:] = trained_perturbed & bool(m["value"])
                restart()
            elif c == "reset":
                restart()
            elif c == "rest":
                set_rest(bool(m["value"]))
                restart()
            elif c == "pause_start":
                pause_at_start = bool(m["value"])
            elif c == "step":
                step_once = True
            elif c == "policy":
                try:
                    active, policy_label = player(m["path"]), m["label"]
                    conn.send({"kind": "status", "text": f"policy: {m['label']}"})
                except Exception as exc:
                    conn.send({"kind": "status", "text": f"**could not load** {m['label']}: {exc}"})
                restart()
        watch = offset
        if (running or step_once) and active is not None:
            step_once = False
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
                    ends[why] = ends.get(why, 0) + 1
                    if i == watch:
                        last_end = f"{why} after {g:.0f} goals"
                        if pause_at_start:                     # the env auto-reset: hold its new first frame
                            running = False
                            conn.send({"kind": "paused"})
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
        stats = {"episodes": len(g), "goals": sum(g) / len(g) if g else None,
                 "one": sum(x >= 1 for x in g) / len(g) if g else None, "ends": dict(ends)}
        q = env.robot.data.joint_pos[watch][env.robot.real_slots(watch)]
        conn.send({"kind": "frame", "q": q.tolist(), "pen": _pose7(pos[watch], quat[watch]),
                   "goal": _pose7(env.goal_pos[watch], env.goal_quat[watch]), "stats": stats,
                   "status": (f"env {watch} · goals **{int(env.successes[watch])}** · goal distance "
                              f"{float(env.goal_dist[watch]) * 1000:.0f} mm · "
                              f"{float(env.episode_length_buf[watch]) * env.step_dt:.1f} s into this goal"
                              + (f"  \nlast episode: {last_end}" if last_end else "")
                              + f"  \n{'running' if running and active is not None else 'paused'} · {steps} steps "
                                f"under {policy_label or 'no policy'}")})


# --- the page -----------------------------------------------------------------------------------------------------
def _pen(server, name: str, length: float, diameter: float, opacity: float = 1.0):
    """The box pen along +x, its tip (+x end) red."""
    import trimesh
    tip = 0.15 * diameter
    body = trimesh.creation.box(extents=(length - tip, diameter, diameter))
    body.apply_translation((-tip / 2, 0.0, 0.0))
    node = server.scene.add_mesh_simple(name, vertices=body.vertices, faces=body.faces, color=(38, 89, 204),
                                        opacity=opacity)
    t = trimesh.creation.box(extents=(tip, diameter, diameter))
    t.apply_translation((length / 2 - tip / 2, 0.0, 0.0))
    server.scene.add_mesh_simple(f"{name}/tip", vertices=t.vertices, faces=t.faces, color=(220, 40, 40),
                                 opacity=opacity)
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

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    sys.path.insert(0, str(REPO))
    run = (REPO / args.run).resolve()
    its = iterations(run)
    if not its:
        raise SystemExit(f"no iteration with a kept policy under {run}")
    first_it = f"generation {args.iteration}" if f"generation {args.iteration}" in its else next(iter(its))
    pop, grid = population(its[first_it]["gen"])
    niches = list(pop)

    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")
    print(f"\n[play-v12] {run.name}: {len(its)} iterations; open http://{socket.gethostname()}:{args.port}\n",
          flush=True)
    with server.gui.add_folder("hand"):
        g_pop = server.gui.add_dropdown("best designs of", tuple(its), initial_value=first_it)
        g_niche = server.gui.add_dropdown("group", tuple(niches), initial_value=niches[0])
        g_hand = server.gui.add_dropdown("hand", tuple(label(h) for h in pop[niches[0]]))
        b_load = server.gui.add_button("load this hand (new sim)")
        md_design = server.gui.add_markdown("")
    with server.gui.add_folder("policy"):
        g_pol = server.gui.add_dropdown("policy after", tuple(its), initial_value=first_it)
        b_pol = server.gui.add_button("use this policy")
    with server.gui.add_folder("play"):
        b_run = server.gui.add_button("run / pause")
        b_step = server.gui.add_button("step once (1/60 s)")
        g_rest = server.gui.add_checkbox("start at the rest pose (fingers at 0, still)", True)
        g_pstart = server.gui.add_checkbox("pause at every episode start", True)
        g_speed = server.gui.add_dropdown("speed", tuple(SPEEDS), initial_value="real time")
        g_det = server.gui.add_checkbox("deterministic (mean action)", False)
        g_push = server.gui.add_checkbox("pushes on the lifted pen (as trained)", True)
        g_env = server.gui.add_slider("which env", 0, max(args.envs - 1, 1), 1, 0)
        b_reset = server.gui.add_button("reset the env(s) and the statistics")
        md_boot = server.gui.add_markdown("")
    server.gui.add_markdown("flexion **blue**, abduction **red**, roll **green** (roll tips striped), palm grey")
    md = server.gui.add_markdown("")
    md_stats = server.gui.add_markdown("")
    st = {"sim": None, "view": {}, "running": False, "design": None, "pop": pop, "policy_label": None,
          "drawn": False}

    def chosen() -> dict:
        hs = st["pop"][str(g_niche.value)]
        labs = [label(h) for h in hs]
        return hs[labs.index(str(g_hand.value))] if str(g_hand.value) in labs else hs[0]

    def send(msg: dict) -> None:
        if st["sim"] is not None:
            st["sim"].send(msg)

    def use_policy() -> None:
        it = str(g_pol.value)
        st["policy_label"] = f"the policy after {it}"
        send({"cmd": "policy", "path": str(its[it]["policy"]), "label": st["policy_label"]})

    def load_design() -> None:
        h = chosen()
        if st["sim"] is not None:
            md_boot.content = "closing the previous sim ..."
            st["sim"].close()
        for k in ("urdf",):
            if k in st["view"]:
                st["view"].pop(k).remove()
        st["drawn"] = False
        mf = tempfile.NamedTemporaryFile("w", suffix="_manifest.json", delete=False)  # template refs: *manifest.json
        json.dump({"generation": 0, "grid": grid, "hands": [{"id": h["id"], "spec": h["spec"]}]}, mf)
        mf.close()
        it = str(g_pol.value)
        st["design"] = h
        md_design.content = f"**{h['id']}** ({label(h)})  \n" + describe(h["spec"])
        st["sim"] = Sim(args.envs, {"train_run": str(its[it]["train_run"]), "manifest": mf.name, "spec": h["spec"]})
        print(f"[play-v12] new sim for {h['id']}", flush=True)

    @g_pop.on_update
    def _(_) -> None:
        st["pop"], _grid = population(its[str(g_pop.value)]["gen"])
        g_niche.options = tuple(st["pop"])
        g_hand.options = tuple(label(h) for h in st["pop"][str(g_niche.value)])

    @g_niche.on_update
    def _(_) -> None:
        g_hand.options = tuple(label(h) for h in st["pop"][str(g_niche.value)])

    @g_hand.on_update
    def _(_) -> None:
        h = chosen()
        cur = st["design"]
        md_design.content = (f"**{h['id']}** ({label(h)})  \n" + describe(h["spec"])
                             + ("" if cur and cur["id"] == h["id"] else "  \n_press **load this design** to play it_"))

    b_load.on_click(lambda _: load_design())
    b_pol.on_click(lambda _: use_policy())
    g_speed.on_update(lambda _: send({"cmd": "speed", "value": SPEEDS[str(g_speed.value)]}))
    g_det.on_update(lambda _: send({"cmd": "det", "value": bool(g_det.value)}))
    g_push.on_update(lambda _: send({"cmd": "pushes", "value": bool(g_push.value)}))
    g_env.on_update(lambda _: send({"cmd": "show", "offset": int(g_env.value)}))
    b_reset.on_click(lambda _: send({"cmd": "reset"}))
    b_step.on_click(lambda _: send({"cmd": "step"}))
    g_rest.on_update(lambda _: send({"cmd": "rest", "value": bool(g_rest.value)}))
    g_pstart.on_update(lambda _: send({"cmd": "pause_start", "value": bool(g_pstart.value)}))

    @b_run.on_click
    def _(_) -> None:
        st["running"] = not st["running"]
        send({"cmd": "run", "value": st["running"]})

    def build_static(m: dict) -> None:
        if "pen" in st["view"]:
            return
        sx, sy, sz, top = m["table"]
        server.scene.add_box("/table", dimensions=(sx, sy, sz), color=(140, 107, 77), position=(0.0, 0.0, top - sz / 2))
        server.scene.add_frame("/base", position=(0.0, 0.0, top), show_axes=False)
        st["view"]["pen"] = _pen(server, "/pen", *m["pen"])
        st["view"]["goal"] = _pen(server, "/goal", *m["pen"], opacity=0.35)

    def stats_md(s: dict) -> str:
        if not s["episodes"]:
            return f"**{st['policy_label'] or 'no policy'}**: no episode finished yet"
        e = ", ".join(f"{a} {b}" for a, b in sorted(s["ends"].items(), key=lambda kv: -kv[1]))
        return (f"**{st['policy_label']}**, since the last change: {s['episodes']} episodes, "
                f"**{s['goals']:.2f} goals / episode**, {100 * s['one']:.0f}% with at least one goal  \nended: {e}")

    if args.group is not None:
        g_niche.value = niches[args.group]
        g_hand.options = tuple(label(h) for h in st["pop"][niches[args.group]])
    g_hand.value = g_hand.options[min(args.hand, len(g_hand.options) - 1)]
    load_design()
    try:
        while True:
            sim = st["sim"]
            for m in sim.messages():
                k = m["kind"]
                if k == "ready":
                    sim.ready = m
                    print(f"[play-v12] sim ready after {time.time() - sim.t_boot:.0f} s", flush=True)
                    build_static(m)
                    v = st["view"]
                    v["urdf"] = ViserUrdf(server, pathlib.Path(m["urdf"]), root_node_name="/base/robot")
                    v["joints"] = m["joints"]
                    st["drawn"] = True
                    for msg in ({"cmd": "speed", "value": SPEEDS[str(g_speed.value)]},
                                {"cmd": "det", "value": bool(g_det.value)}, {"cmd": "pushes", "value": bool(g_push.value)},
                                {"cmd": "show", "offset": int(g_env.value)},
                                {"cmd": "pause_start", "value": bool(g_pstart.value)},
                                {"cmd": "rest", "value": bool(g_rest.value)}, {"cmd": "run", "value": st["running"]}):
                        sim.send(msg)
                    use_policy()
                elif k == "frame":
                    sim.frame = m
                elif k == "paused":
                    st["running"] = False
                elif k == "status":
                    sim.status = m["text"]
                    print(f"[play-v12] {m['text']}", flush=True)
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
            for k in ("pen", "goal"):
                v[k].position, v[k].wxyz = tuple(frame[k][:3]), tuple(frame[k][3:])
            md.content = f"**{st['design']['id']}**  \n" + frame["status"]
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
    ap.add_argument("--envs", type=int, default=1, help="envs of the chosen design")
    ap.add_argument("--run", default="debug_outputs/coevolve/v12/k5_allf")
    ap.add_argument("--iteration", type=int, default=-1, help="the generation shown first (default: the newest)")
    ap.add_argument("--group", type=int, default=None, help="hand group loaded first (0 own designs, 1 Wuji)")
    ap.add_argument("--hand", type=int, default=0, help="hand within that group loaded first")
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
