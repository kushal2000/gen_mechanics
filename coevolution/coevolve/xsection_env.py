"""Promoted 17 Dec 2026 from experiments/30nov_v15/xsection_env.py (unchanged apart from imports) for the general co-evolution driver, coevolution/coevolve/.

Finger cross-section randomisation across a design's copies (30 Nov 2026, v15 = v14 + this; the user's idea).

Every design is trained in several envs (4096 designs x 6 = 24576 per GPU). Copy k of a design gets finger width
WIDTHS_MM[k % 6] (square cross-section; fingertip capsule radius = width / 2, the tip's overall length kept), capped at
the widest its finger spacing allows (v3.clear at that width, the grammar's own check, cached per design). The label is
per design, so it averages over the widths: selection favours designs, and the policy learns grasps, that do not
depend on 20 mm square links (real hands: 15-35 mm, the ladder: boxes vs Wuji's real links halved transfer). Shape is
NOT observed (pure robustness training).

How (the user's call: separate USDs, not per-env overrides): the scene is built as before (each design's template
authored once); then per (design, width) a small USD whose /Robot references that template and overrides each finger
box's wrapper xformOp:scale (lx, w, w), each fingertip capsule's radius / height and the link bodies' mass / diagonal
inertia (scaled with the cross-section area); each env's reference is pointed at its copy's file before the sim starts.
Physics is parsed per env (replicate_physics is off for multi-hand scenes), so every copy really has its own fingers.
Only grammar finger colliders are touched: boxes with a 20 mm square section, capsules of 10 mm radius.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
from coevolution.coevolve.allfingers_env import AllFingersOlympicsEnv  # noqa: E402

WIDTHS_MM = tuple(float(w) for w in os.environ.get("XSEC_WIDTHS", "15,17,19,21,23,25").split(","))
BASE_W = 0.02                                   # the grammar's link width (m)


def _wmax(job):
    """The widest square finger (mm, from WIDTHS_MM, descending) at which a design still passes v3.clear."""
    spec_path, widths = job
    cache = Path(spec_path).with_name("xsection_wmax.json")
    if cache.exists():
        try:
            return spec_path, json.loads(cache.read_text())["wmax_mm"]
        except Exception:
            pass
    sys.path.insert(0, str(REPO))
    from hand_sampler.grammar import hand as gh, v3
    v3.configure("v10")
    d = json.loads(Path(spec_path).read_text())["design"]
    h = v3.hand_from_dict(d if isinstance(d, dict) else json.loads(d))
    best = min(widths)
    for w in sorted(widths, reverse=True):
        if w <= 20 or v3.clear(gh.Hand(fingers=tuple(v3.as_v3(f, width=int(round(w))) for f in h.fingers))):
            best = w
            break
    try:
        cache.write_text(json.dumps({"wmax_mm": best, "widths_tested": list(widths)}))
    except OSError:
        pass
    return spec_path, best


class XSectionOlympicsEnv(AllFingersOlympicsEnv):
    def _setup_scene(self) -> None:
        super()._setup_scene()
        if os.environ.get("XSEC_ON", "1") != "0" and getattr(self.hand_set, "layout", "") == "template":
            self._apply_cross_sections()

    def _apply_cross_sections(self) -> None:
        import time
        from multiprocessing import Pool
        import omni.usd
        from pxr import Gf, Sdf, Usd, UsdGeom
        t0 = time.time()
        stage = omni.usd.get_context().get_stage()
        layer = stage.GetRootLayer()
        hand_of_env = self.hand_of_env.cpu().numpy()
        specs = [s.name for s in self.hand_set.specs]
        n_hands = len(specs)
        # 1. each hand's finger colliders and link bodies, read once from its first env
        first = {}
        for e, h in enumerate(hand_of_env):
            first.setdefault(int(h), e)
        layout = {}                                    # hand -> (boxes [(rel, lx)], caps [(rel, h, r)], bodies [(rel, m, I)])
        for h, e in first.items():
            root = f"/World/envs/env_{e}/Robot"
            boxes, caps, bodies = [], [], set()
            for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
                t = p.GetTypeName()
                if t == "Cube":
                    w = p.GetParent(); sc = w.GetAttribute("xformOp:scale").Get()
                    if sc is not None and abs(sc[1] - BASE_W) < 1e-4 and abs(sc[2] - BASE_W) < 1e-4:
                        boxes.append((str(w.GetPath())[len(root):], float(sc[0]))); bodies.add(_body_of(w, root))
                elif t == "Capsule":
                    r = p.GetAttribute("radius").Get(); hh = p.GetAttribute("height").Get()
                    if r is not None and abs(r - BASE_W / 2) < 1e-4:
                        caps.append((str(p.GetPath())[len(root):], float(hh), float(r))); bodies.add(_body_of(p, root))
            bl = []
            for b in sorted(bodies):
                bp = stage.GetPrimAtPath(root + b)
                m = bp.GetAttribute("physics:mass").Get(); I = bp.GetAttribute("physics:diagonalInertia").Get()
                if m is not None and I is not None:
                    bl.append((b, float(m), tuple(float(v) for v in I)))
            layout[h] = (boxes, caps, bl)
        t1 = time.time()
        # 2. per design, the widest width its spacing allows (cached next to the design)
        jobs = [(str(REPO / s) if not Path(s).is_absolute() else s, WIDTHS_MM) for s in specs]
        # 1 Dec 2026: NO multiprocessing here. Forking a Pool inside this process (after CUDA / PhysX are initialised)
        # intermittently crashed setup ("CUDA error: initialization error" in omni.physx.fabric, then segfaults; v15 gen
        # 6, EvoDex gen-0 p0). The drivers now precompute xsection_wmax.json for every design they build
        # (experiments/30nov_v15_evo/coevolve_v15e.py precompute_xsec); anything still missing is computed here, serially.
        missing = [j for j in jobs if not Path(j[0]).with_name("xsection_wmax.json").exists()]
        if missing:
            print(f"[xsection] computing {len(missing)} missing width caps in-process (no fork)", flush=True)
        wmax = dict(_wmax(j) for j in jobs)
        cap_of = [wmax[j[0]] for j in jobs]
        t2 = time.time()
        # 3. one small USD per (design, width): /Robot references the design's base template and overrides only its finger
        #    colliders and link masses; each env's reference is pointed at its copy's file (20 mm copies keep the base).
        base = {}
        for env_path in self.scene.env_prim_paths:
            e = int(env_path.rsplit("_", 1)[1]); h = int(hand_of_env[e])
            if h not in base:
                refs = layer.GetPrimAtPath(f"{env_path}/Robot").referenceList.explicitItems
                base[h] = refs[0].assetPath
        count = np.zeros(n_hands, int); env_w = np.zeros(len(hand_of_env))
        for e, h in enumerate(hand_of_env):
            h = int(h); env_w[e] = min(WIDTHS_MM[count[h] % len(WIDTHS_MM)], cap_of[h]); count[h] += 1
        files, n_files = {}, 0
        for h in range(n_hands):
            boxes, caps, bl = layout[h]
            for wmm in sorted({float(w) for w, hh in zip(env_w, hand_of_env) if int(hh) == h}):
                if abs(wmm - BASE_W * 1000) < 1e-6:
                    continue
                w = wmm / 1000.0
                vf = Path(base[h]).with_name(f"xsec_{int(round(wmm * 10)):04d}.usd")
                vl = Sdf.Layer.CreateNew(str(vf))
                with Sdf.ChangeBlock():
                    rp = Sdf.CreatePrimInLayer(vl, "/Robot"); rp.specifier = Sdf.SpecifierDef; rp.typeName = "Xform"
                    rp.referenceList.explicitItems.append(Sdf.Reference(base[h], Sdf.Path("/Robot")))
                    for rel_, lx in boxes:
                        sp = Sdf.CreatePrimInLayer(vl, "/Robot" + rel_)
                        a = Sdf.AttributeSpec(sp, "xformOp:scale", Sdf.ValueTypeNames.Double3); a.default = Gf.Vec3d(lx, w, w)
                    for rel_, hh, r in caps:
                        sp = Sdf.CreatePrimInLayer(vl, "/Robot" + rel_)
                        a = Sdf.AttributeSpec(sp, "radius", Sdf.ValueTypeNames.Double); a.default = w / 2
                        a = Sdf.AttributeSpec(sp, "height", Sdf.ValueTypeNames.Double); a.default = max(hh + 2 * r - w, 1e-4)
                    f = (w / BASE_W) ** 2                    # cross-section area ratio
                    for b, m, I in bl:
                        sp = Sdf.CreatePrimInLayer(vl, "/Robot" + b)
                        a = Sdf.AttributeSpec(sp, "physics:mass", Sdf.ValueTypeNames.Float); a.default = m * f
                        a = Sdf.AttributeSpec(sp, "physics:diagonalInertia", Sdf.ValueTypeNames.Float3); a.default = Gf.Vec3f(*(v * f for v in I))
                vl.defaultPrim = "Robot"; vl.Save()
                files[(h, wmm)] = str(vf); n_files += 1
        n_over = 0
        with Sdf.ChangeBlock():
            for env_path in self.scene.env_prim_paths:
                e = int(env_path.rsplit("_", 1)[1]); key = (int(hand_of_env[e]), float(env_w[e]))
                if key in files:
                    spec = layer.GetPrimAtPath(f"{env_path}/Robot")
                    spec.referenceList.ClearEditsAndMakeExplicit()
                    spec.referenceList.explicitItems.append(Sdf.Reference(files[key], Sdf.Path("/Robot")))
                    n_over += 1
        widths = env_w
        self.xsection_width_mm = widths
        capped = sum(c < max(WIDTHS_MM) for c in cap_of)
        print(f"[xsection] widths {WIDTHS_MM} mm over each design's copies: {n_files} variant USDs, {n_over} of {len(hand_of_env)} envs referencing one; "
              f"{capped}/{n_hands} designs capped below {max(WIDTHS_MM):g} mm by spacing; env width mean {widths.mean():.1f} mm "
              f"(read {t1 - t0:.0f} s, caps {t2 - t1:.0f} s, author {time.time() - t2:.0f} s)", flush=True)


def _body_of(prim, root: str) -> str:
    """The robot body (direct child of the robot root) a prim belongs to, as a path relative to the root."""
    p = prim
    while p.GetParent() and str(p.GetParent().GetPath()) != root:
        p = p.GetParent()
    return str(p.GetPath())[len(root):]
