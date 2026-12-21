"""Promoted 17 Dec 2026 from experiments/30nov_v15_seed/niches_v15.py (unchanged apart from imports) for the general co-evolution driver, coevolution/coevolve/.

v15 niche cells (30 Nov 2026, agreed with the user; see experiments/30nov_v15_plan/NOTES.md), computed from the DESIGN
(fast; v3 grammar, configure("v10")). Mirrors the URDF measurement in experiments/30nov_v15_plan/analysis/niche_space_v15.py:
  fingers 2..6
  identity   uniform / modular / mosaic: digit type = its joint sequence, each joint's axis relative to the digit's roll with
             signs folded (azimuth folded into [0, 90], |elevation|); lengths, placement, facing, tilt ignored.
             modular = a group of >= max(2, n/2) identical digits; uniform = one type
  spread     s60 / s120 / s240 / s360: 360 - the largest gap between facings
  prehension curl / balanced / steer: hinge share (joints parallel to the digit's last joint, i.e. flexion) >= 0.8 / <= 0.5
  size       tiny / mid / large: descriptors_v3 reach edges (120 / 175 mm), v3.design_reach_mm
  base       kn1dof / knFA / knAF: v3.base_type, the hand's majority (grammar hands are one type)
Cell name: f{n}_{identity}_{spread}_{prehension}_{size}_{base}."""
from __future__ import annotations

import collections
import itertools

IDENTITY = ("uniform", "modular", "mosaic")
SPREAD = ("s60", "s120", "s240", "s360")
PREHENSION = ("curl", "balanced", "steer")
SIZE = ("tiny", "mid", "large")
BASE = ("kn1dof", "knFA", "knAF")
FINGERS = (2, 3, 4, 5, 6)


def all_cells() -> list[str]:
    return [f"f{n}_{i}_{s}_{p}_{z}_{b}" for n, i, s, p, z, b in itertools.product(FINGERS, IDENTITY, SPREAD, PREHENSION, SIZE, BASE)
            if not (n == 2 and i == "modular")]


def _joint_sig(f, jt):
    from hand_sampler.grammar import v3
    az = (int(jt.axis[0]) - v3.roll_of(f)) % 180
    return (min(az, 180 - az), abs(int(jt.axis[1])))


def digit_sig(f) -> tuple:
    return tuple(_joint_sig(f, jt) for jt in f.joints)


def identity_of(hand) -> tuple[str, list[int]]:
    c = collections.Counter(digit_sig(f) for f in hand.fingers)
    p = sorted(c.values(), reverse=True); n = len(hand.fingers)
    if len(p) == 1:
        return "uniform", p
    return ("modular" if p[0] >= max(2, n / 2) else "mosaic"), p


def hinge_share(hand) -> float:
    tot = hin = 0
    for f in hand.fingers:
        last = _joint_sig(f, f.joints[-1])
        for jt in f.joints:
            tot += 1; hin += _joint_sig(f, jt) == last
    return hin / tot


def features(hand) -> dict:
    from hand_sampler.grammar import v3
    from coevolution.evolution import descriptors_v3 as d3
    ident, part = identity_of(hand)
    sp = 360.0 - v3.design_gap_deg(hand); hs = hinge_share(hand); r = v3.design_reach_mm(hand)
    bases = collections.Counter(v3.base_type(f) for f in hand.fingers)
    return dict(fingers=len(hand.fingers), identity=ident, partition=part, spread_deg=sp, hinge_share=hs, reach_mm=r,
                base=bases.most_common(1)[0][0])


def cell_of_features(f: dict) -> str:
    from coevolution.evolution import descriptors_v3 as d3
    sp = f["spread_deg"]; hs = f["hinge_share"]
    s = "s60" if sp <= 60 else "s120" if sp <= 120 else "s240" if sp <= 240 else "s360"
    p = "curl" if hs >= 0.8 else "steer" if hs <= 0.5 else "balanced"
    z = d3.REACH_NAMES[int(sum(f["reach_mm"] >= e for e in d3.REACH_EDGES[1:-1]))]
    return f"f{f['fingers']}_{f['identity']}_{s}_{p}_{z}_{f['base']}"


def cell(hand) -> str:
    return cell_of_features(features(hand))


__all__ = ["all_cells", "cell", "features", "cell_of_features", "identity_of", "hinge_share", "digit_sig"]
