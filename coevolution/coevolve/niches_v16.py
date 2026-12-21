"""Promoted 17 Dec 2026 from experiments/01dec_v16/niches_v16.py (unchanged apart from imports) for the general co-evolution driver, coevolution/coevolve/.

v16 niche cells (1 Dec 2026): v15's cells (experiments/30nov_v15_seed/niches_v15.py, unchanged) x a JOINTS-PER-FINGER axis
(the user: "for v16, why not add some motor count niche too to target dex3"). Mean joints per finger = the hand's joints /
its fingers:  sparse <= 2.5  |  mid <= 3.5  |  full > 3.5.
Vendor hands (URDF): Dex3 7/3 = 2.33 and XHand 12/5 = 2.4 are sparse -- the two body plans v15 hardly holds (15 of 1,890
three-finger designs in v15's gen-9 archive had <= 8 joints); Wuji, Allegro, LEAP, Tesollo, Shadow, SHARPA are full.
Grammar fingers have 2-4 joints (v3.MIN_JOINTS / MAX_JOINTS) and a knFA finger at least 3 (F, A, ..., F), so a knFA hand
cannot be sparse. Cell name: <v15 cell>_j{sparse|mid|full}."""
from __future__ import annotations

import sys
from pathlib import Path

from coevolution.coevolve import niches_v15 as nv  # noqa: E402

JOINTS = ("sparse", "mid", "full")


def joints_bin(mean_joints_per_finger: float) -> str:
    return "sparse" if mean_joints_per_finger <= 2.5 else "mid" if mean_joints_per_finger <= 3.5 else "full"


def joints_bin_of(hand) -> str:
    return joints_bin(sum(len(f.joints) for f in hand.fingers) / len(hand.fingers))


def feasible(v15_cell: str, jb: str) -> bool:
    return not (jb == "sparse" and v15_cell.endswith("_knFA"))


def cell(hand) -> str:
    return f"{nv.cell(hand)}_j{joints_bin_of(hand)}"


def all_cells(v15_cells) -> list[str]:
    return [f"{c}_j{j}" for c in v15_cells for j in JOINTS if feasible(c, j)]


__all__ = ["JOINTS", "joints_bin", "joints_bin_of", "cell", "all_cells", "feasible"]
