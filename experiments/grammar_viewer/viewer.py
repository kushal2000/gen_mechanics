"""The grammar viewer (viser): one compact panel for the hand grammar.

    .venv_viewer/bin/python experiments/grammar_viewer/viewer.py --port 8080 --host 127.0.0.1

Grammar (Random, "found after N tries"), Rules (Feetech Rules / No Rules /
Custom Rules, the limits in plain words), Viability (C1 and C2, one line
each), Commercial hand (the conformed hand over its URDF meshes, with its
fit), Mutation (one grid: 10 mm / 30 deg, bases by the grid pitch; only the
operators that can act are shown), Build ("Generate full design": the
hand's printable parts, parts list and assembly steps as a zip, the parts
drawn over the hand; needs OpenSCAD) and Pose (curl, palm bend, re-centre).
CPU only; Isaac is never imported.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(HERE), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import viser  # noqa: E402

from hand_sampler.grammar import build_conformed  # noqa: E402
from hand_sampler.grammar import commercial as gcom  # noqa: E402
from hand_sampler.grammar import conform as gcf  # noqa: E402
from hand_sampler.grammar import derive as gdv  # noqa: E402
from hand_sampler.grammar import operators as gops  # noqa: E402
from hand_sampler.grammar import space as gspace  # noqa: E402
from hand_sampler.grammar import viability as gvb  # noqa: E402
from hand_sampler.grammar.fk import forward_kinematics  # noqa: E402
from hand_sampler.grammar.hand import (  # noqa: E402
    FEETECH_COARSE_RULES, FEETECH_RULES, MOUNT_DEPTH_MM, NO_RULES, PLATE_HALF_MM, Hand, Rules, check, hand_from_json,
    parameter_count)

from gviewer import draw  # noqa: E402
from gviewer import meshes as gmesh  # noqa: E402

COARSE, FEETECH, NONE, CUSTOM = "Feetech coarse", "Feetech fine", "No Rules", "Custom Rules"
RULE_SETS: Dict[str, Optional[Rules]] = {COARSE: FEETECH_COARSE_RULES, FEETECH: FEETECH_RULES, NONE: NO_RULES,
                                         CUSTOM: None}
KINDS_ONLY, ALL_AXES = "the three kinds", "31 directions"
NO_HAND = "(none)"
MAX_TRIES = 2000
MESH_OPACITY = 0.35
OBJECT_HALF_M = 0.036
"""The repose task's cube (72 mm), shown where it starts."""
PRINTED_LINK_RGB, PRINTED_PALM_RGB = (150, 175, 215), (175, 180, 190)   # generated parts: links, palm side
SERVO_RGB, HORN_RGB = (60, 60, 66), (220, 220, 225)                      # Feetech's case, its horns

C1_HINT = ("Every two solids (servo-sized links, base motors, the mount, the hinge motor, the palm) keep one printed "
           "wall (2 mm) apart with every joint at 0 (where episodes start: the fingers open), "
           "except parts that touch by construction (a joint's two sides, a motor in its palm pocket); no base "
           "motor in a palm cut's seam.")
C2_HINT = ("At least one pair of fingers whose fingertips can meet above the palm: each fingertip is swept over its "
           "own joints' ranges; only positions above the plate and over the palm count; two fingers pass if their "
           "swept tips come within 20 mm. Every commercial hand passes.")


def _verdict(ok: Optional[bool]) -> str:
    return "n/a" if ok is None else ("PASS" if ok else "FAIL")


class GrammarViewer:
    """State and callbacks. GUI callbacks call these public methods; tests can
    call them directly (`wait=True` runs a job synchronously)."""

    def __init__(self, server: viser.ViserServer, *, seed: int = 20261007, build_initial: bool = True):
        self.server = server
        self.lock = threading.RLock()
        self.rng = np.random.default_rng(seed)
        self.hand: Optional[Hand] = None
        self.history: List[Hand] = []
        self.commercial: Optional[dict] = None       # the conformed record shown, if any
        self.real: Optional[gcom.RealHand] = None
        self.jmap: Dict[str, Any] = {}
        self.viability: Optional[gvb.Viability] = None
        self.tries = 0
        self.last_change = ""
        self._job_running = False
        self._gate = threading.Lock()
        self._suppress = False
        self.records = build_conformed.load()

        server.scene.set_up_direction("+z")
        server.scene.add_grid("/grid", width=0.6, height=0.6, cell_size=0.02, plane="xy",
                              position=(0.0, 0.0, -(PLATE_HALF_MM + MOUNT_DEPTH_MM) * 1e-3 - 0.002))
        self.drawing = draw.HandDrawing(server, "/hand")
        self.overlay = draw.MeshOverlay(server, "/hand/urdf")
        self.printed = draw.MeshOverlay(server, "/hand/printed")
        self.kit = None                               # the last generated design and its hand
        self.kit_hand: Optional[Hand] = None
        self.printed_frames: Dict[str, tuple] = {}     # printed part or servo -> (its rigid body, frame there, mm)
        self._finishing: Optional[threading.Thread] = None   # the last kit's checks, pictures and zip, in the background
        self._build_gui()
        if build_initial:
            self.random(wait=True)

    # ------------------------------------------------------------------ jobs
    def busy(self) -> bool:
        return self._job_running

    def run_job(self, name: str, fn: Callable[[], None], wait: bool = False) -> bool:
        with self._gate:
            if self._job_running:
                self.md_status.content = f"busy ({name} ignored)"
                return False
            self._job_running = True

        def body():
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self.md_status.content = f"error in {name}: {type(exc).__name__}: {exc}"
            finally:
                self._job_running = False

        t = threading.Thread(target=body, daemon=True)
        t.start()
        if wait:
            t.join()
        return True

    # ---------------------------------------------------------------- build
    def generate_design(self, client=None, wait: bool = False) -> bool:
        """The hand's printable kit (`hand_sampler.cad`): its parts rendered
        with OpenSCAD and drawn over the hand first; then, in the background
        while the hand can be looked at and changed, the checks, the print
        layout, the assembly pictures and steps and the zip, which is then
        sent to that browser (`wait`: all of it before returning)."""
        if self.hand is None:
            return False

        def job():
            from hand_sampler.cad import package as gcad

            hand = self.hand
            t0 = time.time()

            def say(s: str) -> None:
                self.md_build.content = f"{s} ({time.time() - t0:.0f} s)"

            if self._finishing is not None:
                self._finishing.join()                 # one kit written at a time (the same hand: one folder)
            name = str(self.gui_name.value).strip() or time.strftime("hand_%Y%m%d_%H%M%S")
            kit = gcad.build_parts(hand, progress=say, name=name, tpu_tips=bool(self.gui_tpu.value))
            with self.lock:
                self.kit, self.kit_hand = kit, hand
                self._build_printed()
                self._render_pose()
            say(f"{len(kit.parts)} parts drawn; checking them and writing the kit in the background")

            def finish() -> None:
                current = lambda: self.kit is kit
                try:
                    gcad.finish(kit, progress=lambda s: say(s) if current() else None)
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    if current():
                        self.md_build.content = f"error writing the kit: {type(exc).__name__}: {exc}"
                    return
                rep = kit.report
                verdict = ("every check passes" if rep.ok else
                           f"{len(rep.clashes) + sum(not p['ok'] for p in rep.parts.values())} problems (see checks.md)")
                if current():
                    self.md_build.content = (f"{len(kit.parts)} parts in {kit.seconds:.0f} s, {verdict}. "
                                             f"Kit: `{kit.zip_path}`" + (" (downloading)" if client is not None else ""))
                    if client is not None:
                        client.send_file_download(kit.zip_path.name, kit.zip_path.read_bytes())

            if wait:
                finish()
            else:
                self._finishing = threading.Thread(target=finish, daemon=True)
                self._finishing.start()

        return self.run_job("design", job, wait)

    def _build_printed(self) -> None:
        """The kit's parts and its servos (Feetech's model where its meshes
        are in `outputs/build_ref`, `hand_sampler.cad.servo_mesh`), each with
        the rigid body it moves with and its frame there (mm)."""
        import trimesh

        from hand_sampler.cad import package as gcad_pkg
        from hand_sampler.cad import servo_mesh

        class _Set:
            def __init__(self, pieces):
                self.pieces = pieces

        pieces, colors, frames = {}, {}, {}
        for n, (body, M) in self.kit.part_frames().items():
            path = self.kit.folder / gcad_pkg.PARTS_DIR / f"{n}.stl"
            if path.exists():
                pieces[n] = [trimesh.load(str(path), force="mesh")]
                colors[n] = PRINTED_PALM_RGB if body[0] == "palm" else PRINTED_LINK_RGB
                frames[n] = (body, M)
        case, driven, idler = servo_mesh.load()
        for sp in self.kit.design.servos.values():
            tag = "_".join(str(k) for k in sp.key)
            pieces[f"servo_{tag}"], colors[f"servo_{tag}"] = [case], SERVO_RGB
            frames[f"servo_{tag}"] = (sp.parent, sp.S_parent)
            pieces[f"horns_{tag}"] = [driven] + ([idler] if sp.idler_horn else [])
            colors[f"horns_{tag}"], frames[f"horns_{tag}"] = HORN_RGB, (sp.child, sp.S_child)
        self.printed_frames = frames
        self.printed.build(_Set(pieces), color=PRINTED_LINK_RGB, colors=colors, scale=1e-3, solid=True)
        self._sync_printed()

    def _printed_on(self) -> bool:
        return bool(self.gui_printed.value) and self.kit is not None and self.kit_hand == self.hand

    def _sync_printed(self) -> None:
        """Printed parts and servos shown stand in for the grammar's bodies."""
        on = self._printed_on()
        self.printed.set_visible(on)
        self.drawing.set_shown(not on)

    def _printed_poses(self, q: np.ndarray) -> Dict[str, np.ndarray]:
        pose = gdv.fk(self.hand, q)
        out = {}
        for n, (body, M) in self.printed_frames.items():
            if body[0] == "link":
                B = pose.links[body[1]][body[2]]
            elif body == ("palm", 0):
                B = pose.palm[0]
            else:
                B = np.eye(4)
            Mm = M.copy()
            Mm[:3, 3] *= 1e-3
            out[n] = B @ Mm
        return out

    def wait_idle(self, timeout: float = 120.0) -> bool:
        t0 = time.time()
        while self.busy() and time.time() - t0 < timeout:
            time.sleep(0.02)
        return not self.busy()

    # ------------------------------------------------------------------ rules
    def rules(self) -> Rules:
        """The rules the panel shows (always inside the grammar's limits)."""
        types = ("hinge",) + (("coupled",) if self.gui_coupled.value else ()) + (
            ("sliding",) if self.gui_sliding.value else ())
        return Rules(joint_types=types, max_fingers=int(self.gui_fingers.value), max_joints=int(self.gui_joints.value),
                     max_palm_joints=int(self.gui_palm.value), max_finger_length_mm=int(self.gui_length.value),
                     base_pitch_mm=int(self.gui_pitch.value), max_link_mm=int(self.gui_link_max.value),
                     base_distance_mm=(int(self.gui_base_min.value), int(self.gui_base.value)),
                     outward_facing=bool(self.gui_outward.value), buildable_links=bool(self.gui_buildable.value),
                     mount_at_centre=bool(self.gui_centre.value), link_step_mm=int(self.gui_link_step.value),
                     axis_step_deg=90 if self.gui_axes.value == KINDS_ONLY else 30,
                     tip_grip_mm=FEETECH_RULES.tip_grip_mm).clamp()     # with servo floors: room for a gel cot

    def _show_rules(self, r: Rules) -> None:
        self._suppress = True
        try:
            self.gui_fingers.value = r.max_fingers
            self.gui_joints.value = r.max_joints
            self.gui_palm.value = r.max_palm_joints
            self.gui_coupled.value = "coupled" in r.joint_types
            self.gui_sliding.value = "sliding" in r.joint_types
            self.gui_length.value = r.max_finger_length_mm
            self.gui_link_max.value = r.max_link_mm
            self.gui_pitch.value = r.base_pitch_mm
            self.gui_base_min.value = r.base_distance_mm[0]
            self.gui_base.value = r.base_distance_mm[1]
            self.gui_outward.value = r.outward_facing
            self.gui_buildable.value = r.buildable_links
            self.gui_centre.value = r.mount_at_centre
            self.gui_link_step.value = r.link_step_mm
            self.gui_axes.value = KINDS_ONLY if r.axis_step_deg >= 90 else ALL_AXES
        finally:
            self._suppress = False

    def choose_rules(self, name: str) -> None:
        if RULE_SETS.get(name) is not None:
            self._show_rules(RULE_SETS[name])
        self._suppress = True
        self.gui_rules.value = name
        self._suppress = False
        self._after_rules()

    def _on_field(self) -> None:
        if self._suppress:
            return
        r = self.rules()
        name = next((n for n, v in RULE_SETS.items() if v is not None and v == r), CUSTOM)
        self._suppress = True
        self.gui_rules.value = name
        self._suppress = False
        self._after_rules()

    def _after_rules(self) -> None:
        with self.lock:
            self.md_space.content = gspace.summary(self.rules())
            self._update_status()
            self._update_operator_buttons()

    # ------------------------------------------------------------------ actions
    def random(self, wait: bool = False, max_tries: int = MAX_TRIES) -> bool:
        def job():
            rules = self.rules()
            for n in range(1, max_tries + 1):
                try:
                    h = gops.random_hand(self.rng, rules)
                except gops.NoHand as exc:
                    self.md_random.content = f"no hand under these rules: {exc}"
                    return
                v = gvb.viability(h)
                if self._required_ok(v):
                    self.tries = n
                    self._set_hand(h, history="reset", commercial=None, viability=v, frame=True)
                    self.md_random.content = f"found after {n} {'try' if n == 1 else 'tries'}"
                    return
            self.md_random.content = f"no hand passed the checks in {max_tries} tries"
        return self.run_job("random", job, wait)

    def _required_ok(self, v: gvb.Viability) -> bool:
        return (not self.gui_c1.value or v.c1.ok) and (not self.gui_c2.value or v.c2.ok)

    def load_hand(self, hand: Hand, wait: bool = False, name: str = "") -> bool:
        """Show `hand` (e.g. a generated design's hand.json, `--hand-file`):
        the same hand again after the rules change what a seed draws."""
        def job():
            self._set_hand(hand, history="reset", commercial=None, viability=gvb.viability(hand), frame=True)
            self._name(name)
            self.md_random.content = "loaded from a file"
        return self.run_job("load", job, wait)

    def load_commercial(self, hand_id: str, wait: bool = False) -> bool:
        def job():
            rec = self.records[hand_id]
            real = gcom.load_real_hand(hand_id)
            self.jmap = gcf.urdf_joint_map(rec["hand"], rec["palm_T"], rec["q_off"], rec["name_map"], real)
            self.real = real
            entry = gcom.entry(hand_id)
            path = gcom.mesh_path(entry)
            ms = gmesh.load_link_meshes(path, fallback_dirs=[Path(d) for d in entry.get("mesh_dirs") or []])
            self.overlay.build(ms, MESH_OPACITY, scale=float(rec.get("scale", 1.0)))
            self.overlay.set_visible(bool(self.gui_meshes.value))
            self._set_hand(rec["hand"], history="reset", commercial=rec, viability=gvb.viability(rec["hand"]),
                           frame=True)
            self._name(hand_id)
            self._suppress = True
            self.gui_hand.value = hand_id
            self._suppress = False
            n = parameter_count(rec["hand"])
            fit = (f"{rec['max_joint_mm']:.1f} mm joints, {rec['max_axis_deg']:.1f}° axes, {rec['max_tip_mm']:.1f} mm "
                   f"tips ({'within' if rec['within_target'] else 'outside'} {gcf.TARGET_MM:g} mm / "
                   f"{gcf.TARGET_DEG:g}°)")
            rules_note = "follows the rules" if not check(rec["hand"], self.rules()) else "outside these rules"
            built = ("buildable from Feetech servos" if rec.get("buildable", False)
                     else "not buildable from Feetech servos")
            self.md_fit.content = (f"{len(rec['hand'].fingers)} fingers, {n['joints']} joints; shown "
                                   f"{rec.get('scale', 1.0):g} x its size, {built}; fit (at its real size): {fit}; "
                                   f"{rules_note}. Meshes: {ms.summary()}")
        return self.run_job("commercial", job, wait)

    def mutate(self, operator: Optional[str] = None, wait: bool = False) -> bool:
        def job():
            if self.hand is None:
                return
            rules = self.rules()
            if operator is None:
                res = gops.mutate(self.hand, self.rng, rules, tries=len(gops.OPERATORS))
                if res is None:
                    self.md_mut.content = "no operator has a child that keeps the rules and C1"
                    return
                child, name, mv = res
            else:
                res = gops.apply_operator(self.hand, operator, self.rng, rules)
                if res is None:
                    self.md_mut.content = (f"'{gops.OPERATOR_BY_NAME[operator].label}' has no child that keeps the "
                                           f"rules and C1")
                    return
                (child, mv), name = res, operator
            self.last_change = f"{gops.OPERATOR_BY_NAME[name].label}: {mv}"
            self._set_hand(child, history="push", commercial=None,
                           viability=gvb.viability(child), frame=False)
            self.md_mut.content = self.last_change
        return self.run_job("mutate", job, wait)

    def back(self, wait: bool = False) -> bool:
        def job():
            if len(self.history) < 2:
                self.md_mut.content = "nothing to undo"
                return
            self.history.pop()
            h = self.history[-1]
            self._set_hand(h, history="keep", commercial=None, viability=gvb.viability(h), frame=False)
            self.md_mut.content = "back one step"
        return self.run_job("back", job, wait)

    def set_curl(self, frac: float) -> None:
        """Set the curl preset (every bending joint at this fraction of its
        upper limit) and move the joint sliders to it."""
        self.gui_curl.value = float(frac)
        self._apply_presets()

    def set_joint(self, k: int, value_rad: float) -> None:
        """Move joint k (`derive.dofs` order) to `value_rad` (metres for a
        sliding joint), as its slider would."""
        d, h = self.joint_sliders[k]
        h.value = float(value_rad * (1e3 if d.type == "sliding" else 180.0 / np.pi))
        self._on_joint_slider()

    def recentre(self) -> None:
        self._frame_camera()

    # ------------------------------------------------------------------ state
    def _name(self, name: str) -> None:
        """The design name the Build folder starts from (the kit's folder)."""
        if hasattr(self, "gui_name"):
            self.gui_name.value = name

    def _set_hand(self, hand: Hand, history: str, commercial: Optional[dict], viability: gvb.Viability,
                  frame: bool) -> None:
        with self.lock:
            self.hand = hand
            if history == "reset":
                self.history = [hand]
            elif history == "push":
                self.history.append(hand)
            if hand != self.kit_hand and hasattr(self, "gui_name"):
                self.gui_name.value = ""           # another hand: its own name, if it is loaded with one
            if hand != self.kit_hand:
                self.printed.clear()
                self.kit, self.kit_hand = None, None
                self.drawing.set_shown(True)
                self.md_build.content = ""
            if commercial is None:
                self.commercial, self.real, self.jmap = None, None, {}
                self.overlay.clear()
                self.md_fit.content = ""
                self._suppress = True
                self.gui_hand.value = NO_HAND
                self._suppress = False
            else:
                self.commercial = commercial
            self.viability = viability
            # commercial hands are exempt from C1 in the simulator (their bases and links sit closer than
            # servo-sized solids allow; the overlaps are collision-filtered), so they are not painted red
            bad = [(a, b) for a, b, _ in viability.c1.pairs] if self.gui_c1.value else []
            self.drawing.shown = not self._printed_on()
            self.drawing.build(hand, highlight=bad,
                               object_half_m=OBJECT_HALF_M if self.gui_object.value else None,
                               link_opacity=float(self.gui_links.value))
            self.gui_palm_bend.visible = bool(hand.palm_joints)
            self._build_joint_sliders()
            self._render_pose()
            self._update_status()
            self._update_operator_buttons()
            if frame:
                self._frame_camera()

    def preset_q(self) -> np.ndarray:
        """The presets' joint vector: bending joints at curl x their upper
        limit, the palm joint at palm bend x its range, every other joint at 0
        (a commercial hand: added to its zero-pose difference, so curl 0 is
        the real hand's zero pose)."""
        q = gdv.curl_q(self.hand, float(self.gui_curl.value))
        bend = float(self.gui_palm_bend.value)
        for k, d in enumerate(gdv.dofs(self.hand)):
            if d.type == "palm":            # the palm joint at this fraction of its range (+/-30 deg)
                q[k] = bend * d.limits[1]
        if self.commercial is not None:
            q = q + self.commercial["q_off"]
        return gdv.tie(self.hand, q)

    def q(self) -> np.ndarray:
        """The joint vector on screen: the joint sliders (coupled joints
        follow their source)."""
        if not self.joint_sliders:
            return self.preset_q()
        q = np.array([h.value * (1e-3 if d.type == "sliding" else np.pi / 180.0) for d, h in self.joint_sliders])
        return gdv.tie(self.hand, q)

    # ---- joint sliders
    def _build_joint_sliders(self) -> None:
        """One slider per joint of the hand on screen (degrees; mm for a
        sliding joint), set to the presets."""
        for _, h in self.joint_sliders:
            h.remove()
        self.joint_sliders = []
        q = self.preset_q()
        kinds = {"flexion": "bend", "abduction": "spread", "roll": "twist", "sliding": "slide", "palm": "palm cut"}
        with self.joint_folder:
            for k, d in enumerate(gdv.dofs(self.hand)):
                unit = 1e3 if d.type == "sliding" else 180.0 / np.pi
                lo, hi = d.limits[0] * unit, d.limits[1] * unit
                v = float(q[k] * unit)
                label = "palm cut" if d.finger < 0 else f"finger {d.finger + 1} joint {d.index + 1} ({kinds[d.kind]})"
                h = self.server.gui.add_slider(
                    label, float(np.floor(min(lo, v))), float(np.ceil(max(hi, v))), 1.0, v,
                    disabled=d.source >= 0,
                    hint=("follows the joint before it (x1.1)" if d.source >= 0
                          else ("mm" if d.type == "sliding" else "degrees")))
                h.on_update(lambda _: self._on_joint_slider())
                self.joint_sliders.append((d, h))

    def _write_sliders(self, q: np.ndarray) -> None:
        self._suppress_joints = True
        try:
            for (d, h), v in zip(self.joint_sliders, q):
                h.value = float(v * (1e3 if d.type == "sliding" else 180.0 / np.pi))
        finally:
            self._suppress_joints = False

    def _on_joint_slider(self) -> None:
        if self._suppress_joints or self.hand is None:
            return
        with self.lock:
            q = self.q()
            self._write_sliders(q)          # coupled joints follow
            self._render_pose()

    def _apply_presets(self) -> None:
        if self.hand is None:
            return
        with self.lock:
            self._write_sliders(self.preset_q())
            self._render_pose()

    def _render_pose(self) -> None:
        if self.hand is None:
            return
        q = self.q()
        self.drawing.pose(q)
        if self.kit is not None and self.kit_hand == self.hand:
            self.printed.update(self._printed_poses(q))
        if self.commercial is not None and self.real is not None:
            vals = gcf.urdf_joint_values(self.jmap, q, self.commercial["q_off"])
            model = self.real.model
            for c in model.couplings:                       # the URDF's own mimic joints
                if c.dependent not in vals and c.source in vals:
                    vals[c.dependent] = c.multiplier * vals[c.source] + c.offset
            W = forward_kinematics(model, vals)
            Pinv = np.linalg.inv(self.commercial["palm_T"])
            s = float(self.commercial.get("scale", 1.0))
            S = np.diag([s, s, s, 1.0])
            # the fit is of the hand scaled by s about its root: positions x s, meshes x s (overlay.build)
            self.overlay.update({link: Pinv @ (S @ T @ np.diag([1.0 / s, 1.0 / s, 1.0 / s, 1.0])) for link, T in
                                 W.items()})

    def _update_status(self) -> None:
        if self.hand is None:
            return
        v = self.viability
        exempt = ""
        self.gui_c1.label = f"C1 clearance (zero, start): {_verdict(v.c1.ok)} {v.c1.worst_mm:.1f} mm{exempt}"
        best = "none" if not np.isfinite(v.c2.best_mm) else f"{v.c2.best_mm:.1f} mm"
        self.gui_c2.label = f"C2 fingertips meet above palm: {_verdict(v.c2.ok)} {best}"
        problems = check(self.hand, self.rules())
        n = parameter_count(self.hand)
        follows = "follows the rules" if not problems else f"outside the rules: {problems[0]}"
        self.md_rules.content = follows
        self.md_status.content = (f"{len(self.hand.fingers)} fingers, {n['joints']} joints, "
                                  f"{len(self.hand.palm_joints)} palm joints; {n['numbers']} numbers; {follows}")

    def _update_operator_buttons(self) -> None:
        if self.hand is None:
            return
        rules = self.rules()
        for name, b in self.op_buttons.items():
            op = gops.OPERATOR_BY_NAME[name]
            b.visible = gops.can_act(self.hand, op, rules)

    def _frame_camera(self, clients=None) -> None:
        if self.hand is None:
            return
        c, r = self.drawing.bounds(self.q())
        look = tuple(float(v) for v in c)
        pos = tuple(float(v) for v in c + np.array([-1.2, -1.6, 1.4]) * r * 1.6)
        try:                                   # clients that connect later start here
            self.server.initial_camera.position = pos
            self.server.initial_camera.look_at = look
        except AttributeError:
            pass
        # viser moves look_at with the camera when the position is set, so the position goes first, then look_at,
        # in one update
        for client in (clients if clients is not None else self.server.get_clients().values()):
            with client.atomic():
                client.camera.position = pos
                client.camera.look_at = look

    # ------------------------------------------------------------------ GUI
    def _build_gui(self) -> None:
        g = self.server.gui
        g.configure_theme(control_width="medium")
        self.md_status = g.add_markdown("starting ...")

        with g.add_folder("Grammar"):
            btn_random = g.add_button("Random", hint="Draw hands under the rules until the ticked viability checks pass.")
            self.md_random = g.add_markdown("")

        with g.add_folder("Rules"):
            self.gui_rules = g.add_dropdown("rules", list(RULE_SETS), initial_value=COARSE,
                                            hint="Random hands and every mutation follow these rules. Feetech coarse: "
                                                 "hands buildable from Feetech servos, joints on the three kinds, "
                                                 "links in 20 mm steps (where evolution starts). Feetech fine: 31 axis "
                                                 "directions and 10 mm steps (the refinement stage). No Rules: the "
                                                 "whole grammar (coupled and sliding joints too). Editing a field "
                                                 "makes them Custom Rules; fields can only tighten the grammar.")
            r = FEETECH_COARSE_RULES
            self.gui_fingers = g.add_slider("max fingers", 2, 6, 1, r.max_fingers, hint="Fingers per hand: 2-6.")
            self.gui_joints = g.add_slider("max joints per finger", 1, 5, 1, r.max_joints,
                                           hint="Joints per finger: 1-5.")
            self.gui_palm = g.add_slider("max palm joints", 0, 1, 1, r.max_palm_joints,
                                         hint="A palm cut: the part beyond a straight line hinges on the rest "
                                              "(at most one, with a finger on each side).")
            self.gui_coupled = g.add_checkbox("coupled joints", False, hint="A coupled joint follows the joint before "
                                                                            "it in its finger at 1.1 x its angle.")
            self.gui_sliding = g.add_checkbox("sliding joints", False, hint="Sliding (prismatic) joints, like Dex1's "
                                                                            "jaws: in the grammar, not in evolution.")
            self.gui_length = g.add_number("max finger length (mm)", r.max_finger_length_mm, min=10,
                                           max=NO_RULES.max_finger_length_mm, step=10,
                                           hint="Sum of a finger's link lengths (Feetech: 225 mm).")
            self.gui_link_max = g.add_number("max link length (mm)", r.max_link_mm, min=10, max=NO_RULES.max_link_mm,
                                             step=10, hint="The longest link (Feetech: 90 mm).")
            self.gui_link_step = g.add_number("link step (mm)", r.link_step_mm, min=10, max=40, step=10,
                                              hint="Links take their shortest length, then every this many mm "
                                                   "(coarse: 20, fine: 10).")
            self.gui_axes = g.add_dropdown("joint axes", [KINDS_ONLY, ALL_AXES],
                                           initial_value=KINDS_ONLY if r.axis_step_deg >= 90 else ALL_AXES,
                                           hint="The three kinds (bend, spread, twist; coarse) or all 31 directions "
                                                "on the 30 degree grid (fine).")
            self.gui_pitch = g.add_number("base grid (mm)", r.base_pitch_mm, min=10, max=80, step=10,
                                          hint="Finger bases sit on a square grid of this pitch (the coarse stage: "
                                               "40 mm, a servo housing plus room; the fine stage: 10, as the "
                                               "commercial fits).")
            self.gui_base_min = g.add_number("min base distance (mm)", r.base_distance_mm[0], min=10,
                                             max=NO_RULES.base_distance_mm[1], step=10,
                                             hint="Finger bases at least this far from the palm centre.")
            self.gui_base = g.add_number("max base distance (mm)", r.base_distance_mm[1], min=10,
                                         max=NO_RULES.base_distance_mm[1], step=10,
                                         hint="Finger bases at most this far from the palm centre.")
            self.gui_outward = g.add_checkbox("fingers face outward", r.outward_facing,
                                              hint="No finger points back across the palm (tangential is fine).")
            self.gui_buildable = g.add_checkbox("servo link lengths", r.buildable_links,
                                                hint="Links at least as long as two servos need (27-61 mm by their "
                                                     "axes; a shorter link turns a bend servo after it, body on the "
                                                     "back of the finger, or flips a spread servo onto the link after "
                                                     "its joint), fingertips at least 38 mm. Two hinges square to the "
                                                     "finger and to each other, or the second a twist, may share a "
                                                     "point or sit closer than that (side-mounted). Off: 0 or 10-90 "
                                                     "mm, fingertips 10-90 mm.")
            self.gui_centre = g.add_checkbox("mount at the palm's centre", r.mount_at_centre,
                                             hint="The base servos' centre lies within 20 mm of the mount (half "
                                                  "the coarse base step), so no two hands differ only in where the "
                                                  "mount sits. Random hands and mutations move the hand on its "
                                                  "grid to centre it.")
            self.md_rules = g.add_markdown("")
            self.md_space = g.add_markdown(gspace.summary(FEETECH_COARSE_RULES))

        with g.add_folder("Viability"):
            self.gui_c1 = g.add_checkbox("C1 clearance", True, hint=C1_HINT + " Untick: Random stops requiring it.")
            self.gui_c2 = g.add_checkbox("C2 fingertips meet above palm", True,
                                         hint=C2_HINT + " Untick: Random stops requiring it.")

        with g.add_folder("Commercial hand"):
            ids = sorted(self.records)
            self.gui_hand = g.add_dropdown("hand", [NO_HAND] + ids, initial_value=NO_HAND,
                                           hint="A commercial hand conformed onto the grammar (10 mm / 30° grid), "
                                                "over its own URDF meshes.")
            self.gui_meshes = g.add_checkbox("show real meshes", True)
            self.md_fit = g.add_markdown("")

        with g.add_folder("Mutation"):
            btns = g.add_button_group("mutate", ["Random mutation", "Back"])
            self.md_mut = g.add_markdown("")
            self.op_buttons: Dict[str, Any] = {}
            for op in gops.OPERATORS:
                self.op_buttons[op.name] = g.add_button(op.label, hint=op.hover)

        with g.add_folder("Build"):
            self.gui_name = g.add_text("design name", "",
                                       hint="The kit's folder and zip in outputs/designs: the file or commercial "
                                            "hand's name when one is loaded; empty gives hand_<date>_<time>.")
            btn_design = g.add_button("Generate full design",
                                      hint="This hand's printable parts for Feetech HL-3915 servos: OpenSCAD source, "
                                           "STLs turned for strength, the parts list and the assembly steps, "
                                           "checked and zipped (about 10-60 s). The parts are drawn over the hand "
                                           "and the zip downloads.")
            self.gui_tpu = g.add_checkbox("TPU fingertips", False,
                                          hint="Untick (default): fingertips printed whole in hard plastic, the "
                                               "simulator's 28 mm. Tick: a 24.5 mm core under a printed TPU cover "
                                               "(f<i>_cover; a gel cot also fits the core); the kit's name ends _tpu.")
            self.gui_printed = g.add_checkbox("show printed parts", True,
                                              hint="The generated parts over the hand, moving with the joints.")
            self.md_build = g.add_markdown("")

        with g.add_folder("Pose"):
            self.gui_curl = g.add_slider("curl", 0.0, 1.0, 0.01, gdv.START_CURL,
                                         hint="Sets every joint slider: bending joints at this fraction of their "
                                              "range, other joints at 0 (0: the open pose every episode starts "
                                              "from).")
            self.gui_palm_bend = g.add_slider("palm bend", -1.0, 1.0, 0.05, 0.0,
                                              hint="The palm joint at this fraction of its range (±30°): the part "
                                                   "beyond the cut folds. Shown when the hand has a palm cut.")
            self.gui_links = g.add_slider("link bodies", 0.0, 1.0, 0.05, draw.LINK_OPACITY,
                                          hint="Opacity of each link's body (a box around its yoke and the servo it "
                                               "carries, out to the fingertip: what the clearance check and the "
                                               "simulator use). 0 hides them; a failing C1 pair is always shown, "
                                               "in red.")
            self.gui_object = g.add_checkbox("show the object at its start", False,
                                             hint="The repose task's 72 mm cube where an episode starts: over the "
                                                  "palm's centre, at the lowest height where it clears the hand by 5 mm "
                                                  "with the fingers open, as every episode starts.")
            btn_center = g.add_button("re-centre view", hint="Point the camera at the whole hand.")

        self.joint_folder = g.add_folder("Joints", expand_by_default=True)
        self.joint_sliders: List[Any] = []
        self._suppress_joints = False

        btn_random.on_click(lambda _: self.random())
        self.gui_rules.on_update(lambda _: None if self._suppress else self.choose_rules(self.gui_rules.value))
        for h in (self.gui_fingers, self.gui_joints, self.gui_palm, self.gui_coupled, self.gui_sliding,
                  self.gui_length, self.gui_link_max, self.gui_link_step, self.gui_axes, self.gui_pitch,
                  self.gui_base_min, self.gui_base,
                  self.gui_outward, self.gui_buildable, self.gui_centre):
            h.on_update(lambda _: self._on_field())

        @self.gui_hand.on_update
        def _(_):
            if not self._suppress and self.gui_hand.value != NO_HAND:
                self.load_commercial(self.gui_hand.value)

        self.gui_meshes.on_update(lambda _: self.overlay.set_visible(bool(self.gui_meshes.value)))

        def _checks(_):
            with self.lock:
                if self.hand is not None:
                    self._set_hand(self.hand, history="keep", commercial=self.commercial, viability=self.viability,
                                   frame=False)

        self.gui_c1.on_update(_checks)
        self.gui_c2.on_update(_checks)
        self.gui_object.on_update(_checks)

        @btns.on_click
        def _(event):
            (self.mutate if event.target.value == "Random mutation" else self.back)()

        for name, b in self.op_buttons.items():
            b.on_click(lambda _, name=name: self.mutate(name))

        self.gui_curl.on_update(lambda _: self._apply_presets())
        self.gui_palm_bend.on_update(lambda _: self._apply_presets())

        @self.gui_links.on_update
        def _(_):
            with self.lock:
                if self.hand is not None:
                    self.drawing.set_link_opacity(float(self.gui_links.value), self.q())

        btn_center.on_click(lambda _: self.recentre())
        btn_design.on_click(lambda event: self.generate_design(client=event.client))
        self.gui_printed.on_update(lambda _: self._sync_printed())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--hand", default="", help="start with this commercial hand (a manifest id) instead of a random one")
    ap.add_argument("--hand-file", default="", help="start with the hand in this file (a hand.json, as a generated "
                                                     "design writes) instead of a random one")
    ap.add_argument("--generate", action="store_true", help="generate the starting hand's full design, as the Build "
                                                            "folder's button does")
    args = ap.parse_args(argv)
    server = viser.ViserServer(host=args.host, port=args.port, label="grammar viewer")
    app = GrammarViewer(server, build_initial=not (args.hand or args.hand_file))
    if args.hand:
        app.load_commercial(args.hand, wait=True)
    elif args.hand_file:
        app.load_hand(hand_from_json(Path(args.hand_file).read_text()), wait=True,
                      name=Path(args.hand_file).name.split(".")[0])
    if args.generate:
        app.generate_design()
    print(f"grammar viewer at http://{args.host}:{args.port}", flush=True)
    try:
        server.sleep_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
