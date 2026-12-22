"""Promoted 17 Dec 2026 from experiments/01dec_v16/shell_env.py (unchanged apart from imports) for the general co-evolution driver, coevolution/coevolve/.

v16 prototype (1 Dec 2026): finger SHELL randomisation on top of v15's cross-section randomisation.

Why: the 1 Dec collider test (experiments/01dec_calibration_audit/NOTES.md) gave Wuji capsule fingers centred on its
kinematic chain -- the grammar's finger shape -- and v14 gen 21's zero-shot score went 3.98 -> 8.93 goals / episode.
Real fingers are shells that are thicker than wide and sit off the joint chain (LEAP 9 mm, Dex3 12 mm towards the palm);
grammar fingers never are, so the shared policy never learns to grasp with such shells.

What (per design copy k, deterministic, like v15's widths): v15's square width W[k % 6] (capped by finger spacing), then
  * depth  h = w * DEPTH[k % 6]           (the box's second cross-section axis; non-square sections, up to 1.5x)
  * offset o = OFF[k % 6] mm at angle ANG[k % 6] in each finger box's / tip capsule's local cross-section plane
             (the same angle for every link of the copy: a consistent palmar / dorsal / lateral shift)
both shrunk so max(w, h) + 2|o| stays within the design's clearance cap (the widest width v3.clear allows), so
neighbouring fingers keep clearing each other. Link masses / inertias scale with the section area (w x h). Tip capsules
stay round (radius w / 2) and take the offset. Shape is NOT observed (pure robustness training), as in v15.

This file subclasses v15's env; xsection_env.py (imported by the running v15 jobs) is not modified.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np

from coevolution.coevolve import xsection_env as X

# per copy k (with v15's width W[k]): depth factor, offset (mm), offset angle -- depth and offset mostly on different
# copies so each gets the clearance budget (copies 0 / 3 stay v15's plain squares)
DEPTH = tuple(float(v) for v in os.environ.get("SHELL_DEPTH", "1.0,1.5,1.0,1.0,1.0,1.3").split(","))
OFF_MM = tuple(float(v) for v in os.environ.get("SHELL_OFF_MM", "0,0,6,0,8,4").split(","))
ANG_DEG = tuple(float(v) for v in os.environ.get("SHELL_ANG_DEG", "0,90,180,270,45,225").split(","))


def _rot(q) -> np.ndarray:
    """3x3 rotation of a Gf quaternion (or identity when None)."""
    if q is None:
        return np.eye(3)
    w = float(q.GetReal()); x, y, z = (float(v) for v in q.GetImaginary())
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# SHELL_ROTATE_BY_RANK=1 (21 Dec 2026, default off): with fewer than 6 envs per design on a GPU (e.g. 4 x 12,288 envs for
# 4,096 designs: 3 copies each), every rank used to draw copies 0-2 only (the 15-19 mm fingers, never the wider shells).
# On: rank r starts at copy r * copies-per-rank, so the ranks together cover all six shapes.
ROTATE_BY_RANK = os.environ.get("SHELL_ROTATE_BY_RANK", "0") == "1"


CAP_WIDTHS = tuple(float(v) for v in os.environ.get("SHELL_CAP_WIDTHS", "37,35,33,31,29,27,25,23,21,19,17,15").split(","))


def _cap(spec_path: str) -> float:
    """The widest square finger (mm, up to 37) at which the design passes v3.clear -- v15's rule, scanned wider (v15 stops
    at 25 mm, which left no room for offsets); cached next to the design as shell_wmax.json."""
    import json
    cache = Path(spec_path).with_name("shell_wmax.json")
    if cache.exists():
        try:
            return float(json.loads(cache.read_text())["wmax_mm"])
        except Exception:
            pass
    from hand_sampler.grammar import hand as gh, v3
    v3.configure("v10")
    d = json.loads(Path(spec_path).read_text())["design"]
    h = v3.hand_from_dict(d if isinstance(d, dict) else json.loads(d))
    best = min(CAP_WIDTHS)
    for w in CAP_WIDTHS:
        if w <= 20 or v3.clear(gh.Hand(fingers=tuple(v3.as_v3(f, width=int(round(w))) for f in h.fingers))):
            best = w
            break
    try:
        cache.write_text(json.dumps({"wmax_mm": best, "widths_tested": list(CAP_WIDTHS)}))
    except OSError:
        pass
    return best


def _ops(prim):
    """(translate, orient, has_translate_op) of a prim's local xform."""
    order = [str(o) for o in (prim.GetAttribute("xformOpOrder").Get() or [])]
    t = prim.GetAttribute("xformOp:translate").Get() if "xformOp:translate" in order else None
    q = prim.GetAttribute("xformOp:orient").Get() if "xformOp:orient" in order else None
    return t, q, t is not None


class ShellOlympicsEnv(X.XSectionOlympicsEnv):
    def _apply_cross_sections(self) -> None:          # replaces v15's (same structure; adds depth + offset)
        import omni.usd
        from pxr import Gf, Sdf, Usd
        t0 = time.time()
        stage = omni.usd.get_context().get_stage(); layer = stage.GetRootLayer()
        hoe = self.hand_of_env.cpu().numpy(); specs = [s.name for s in self.hand_set.specs]; n_hands = len(specs)
        first = {}
        for e, h in enumerate(hoe):
            first.setdefault(int(h), e)
        layout, n_no_t, op_order = {}, 0, {}
        for h, e in first.items():
            root = f"/World/envs/env_{e}/Robot"
            boxes, caps, bodies = [], [], set()
            for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
                tn = p.GetTypeName()
                if tn == "Cube":
                    w = p.GetParent(); sc = w.GetAttribute("xformOp:scale").Get()
                    if sc is not None and abs(sc[1] - X.BASE_W) < 1e-4 and abs(sc[2] - X.BASE_W) < 1e-4:
                        t, q, ok = _ops(w); n_no_t += not ok
                        boxes.append((str(w.GetPath())[len(root):], float(sc[0]), t, _rot(q))); bodies.add(X._body_of(w, root))
                elif tn == "Capsule":
                    r = p.GetAttribute("radius").Get(); hh = p.GetAttribute("height").Get()
                    if r is not None and abs(r - X.BASE_W / 2) < 1e-4:
                        t, q, ok = _ops(p); n_no_t += not ok
                        ax = str(p.GetAttribute("axis").Get() or "Z")
                        op_order[str(p.GetPath())[len(root):]] = [str(o) for o in (p.GetAttribute("xformOpOrder").Get() or [])]
                        caps.append((str(p.GetPath())[len(root):], float(hh), float(r), t, _rot(q), ax)); bodies.add(X._body_of(p, root))
            bl = []
            for b in sorted(bodies):
                bp = stage.GetPrimAtPath(root + b)
                m = bp.GetAttribute("physics:mass").Get(); I = bp.GetAttribute("physics:diagonalInertia").Get()
                if m is not None and I is not None:
                    bl.append((b, float(m), tuple(float(v) for v in I)))
            layout[h] = (boxes, caps, bl)
        jobs = [(str(X.REPO / s) if not Path(s).is_absolute() else s, X.WIDTHS_MM) for s in specs]
        cap_of = [_cap(j[0]) for j in jobs]
        base = {}
        for env_path in self.scene.env_prim_paths:
            e = int(env_path.rsplit("_", 1)[1]); h = int(hoe[e])
            if h not in base:
                base[h] = layer.GetPrimAtPath(f"{env_path}/Robot").referenceList.explicitItems[0].assetPath
        count = np.zeros(n_hands, int)
        if ROTATE_BY_RANK:
            count += int(os.environ.get("RANK", "0")) * (len(hoe) // n_hands)
        env_key = [None] * len(hoe); env_w = np.zeros(len(hoe)); env_shape = np.zeros((len(hoe), 3))
        for e, h in enumerate(hoe):
            h = int(h); k = count[h] % len(X.WIDTHS_MM); count[h] += 1
            cap = cap_of[h]; w = min(X.WIDTHS_MM[k], cap)                 # v15's width rule (cap >= v15's)
            d = min(w * DEPTH[k % len(DEPTH)], cap)                       # depth, within the cap
            o = max(0.0, min(OFF_MM[k % len(OFF_MM)], (cap - max(w, d)) / 2))   # offset, within the cap
            a = ANG_DEG[k % len(ANG_DEG)]
            env_key[e] = (round(w, 1), round(d, 1), round(o, 1), a if o > 0 else 0.0)
            env_w[e] = w; env_shape[e] = (d, o, a)
        files = {}
        for h in range(n_hands):
            boxes, caps, bl = layout[h]
            for key in sorted({env_key[e] for e in range(len(hoe)) if int(hoe[e]) == h}):
                wmm, dmm, omm, ang = key
                if abs(wmm - X.BASE_W * 1000) < 1e-6 and abs(dmm - wmm) < 1e-6 and omm == 0:
                    continue
                w, d, o = wmm / 1000, dmm / 1000, omm / 1000
                off_local = np.array([0.0, o * math.cos(math.radians(ang)), o * math.sin(math.radians(ang))])
                vf = Path(base[h]).with_name(f"shell_w{int(wmm * 10):04d}_d{int(dmm * 10):04d}_o{int(omm * 10):03d}_a{int(ang):03d}.usd")
                vl = Sdf.Layer.CreateNew(str(vf))
                with Sdf.ChangeBlock():
                    rp = Sdf.CreatePrimInLayer(vl, "/Robot"); rp.specifier = Sdf.SpecifierDef; rp.typeName = "Xform"
                    rp.referenceList.explicitItems.append(Sdf.Reference(base[h], Sdf.Path("/Robot")))
                    for rel, lx, t, R, in boxes:
                        sp = Sdf.CreatePrimInLayer(vl, "/Robot" + rel)
                        Sdf.AttributeSpec(sp, "xformOp:scale", Sdf.ValueTypeNames.Double3).default = Gf.Vec3d(lx, w, d)
                        if o > 0 and t is not None:
                            nt = np.array(t, float) + R @ off_local
                            Sdf.AttributeSpec(sp, "xformOp:translate", Sdf.ValueTypeNames.Double3).default = Gf.Vec3d(*nt)
                    for rel, hh, r, t, R, ax in caps:
                        sp = Sdf.CreatePrimInLayer(vl, "/Robot" + rel)
                        Sdf.AttributeSpec(sp, "radius", Sdf.ValueTypeNames.Double).default = w / 2
                        Sdf.AttributeSpec(sp, "height", Sdf.ValueTypeNames.Double).default = max(hh + 2 * r - w, 1e-4)
                        if o > 0:
                            if t is None:                     # no translate op on the capsule: add one (identity base)
                                t = (0.0, 0.0, 0.0)
                                a_ = Sdf.AttributeSpec(sp, "xformOpOrder", Sdf.ValueTypeNames.TokenArray)
                                a_.default = ["xformOp:translate"] + list(op_order.get(rel, []))
                            i = "XYZ".index(ax[0]) if ax[:1] in ("X", "Y", "Z") else 2
                            perp = [j for j in range(3) if j != i]
                            ol = np.zeros(3); ol[perp[0]], ol[perp[1]] = off_local[1], off_local[2]
                            nt = np.array(t, float) + R @ ol
                            Sdf.AttributeSpec(sp, "xformOp:translate", Sdf.ValueTypeNames.Double3).default = Gf.Vec3d(*nt)
                    f = (w * d) / (X.BASE_W ** 2)
                    for b, m, I in bl:
                        sp = Sdf.CreatePrimInLayer(vl, "/Robot" + b)
                        Sdf.AttributeSpec(sp, "physics:mass", Sdf.ValueTypeNames.Float).default = m * f
                        Sdf.AttributeSpec(sp, "physics:diagonalInertia", Sdf.ValueTypeNames.Float3).default = Gf.Vec3f(*(v * f for v in I))
                vl.defaultPrim = "Robot"; vl.Save()
                files[(h, key)] = str(vf)
        n_over = 0
        with Sdf.ChangeBlock():
            for env_path in self.scene.env_prim_paths:
                e = int(env_path.rsplit("_", 1)[1]); fk = (int(hoe[e]), env_key[e])
                if fk in files:
                    spec = layer.GetPrimAtPath(f"{env_path}/Robot")
                    spec.referenceList.ClearEditsAndMakeExplicit()
                    spec.referenceList.explicitItems.append(Sdf.Reference(files[fk], Sdf.Path("/Robot")))
                    n_over += 1
        self.xsection_width_mm = env_w
        self.shell_depth_off_ang = env_shape
        print(f"[shell] {len(files)} variant USDs, {n_over}/{len(hoe)} envs on one; width mean {env_w.mean():.1f} mm, depth mean "
              f"{env_shape[:, 0].mean():.1f} mm, offset mean {env_shape[:, 1].mean():.1f} mm (max {env_shape[:, 1].max():.1f}); "
              f"{n_no_t} finger prims without a translate op (offset skipped); {time.time() - t0:.0f} s", flush=True)
