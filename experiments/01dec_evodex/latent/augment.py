"""View-B augmentations (1 Dec 2026), the reference recipe mapped onto our grammar's parameters. Reference (EvoDex ICLR
submission code, synthetic/dataset/augment.py + voxel_dataset.py defaults + the lat-32 training script): continuous
z-rotation, anisotropic scale U(0.8, 1.2) per axis, shear <= 0.1, translation, a voxel jitter with p 0.3, and with p 0.1
one view a tip-deleted mutant. Here, on a design dict (the encoder's input only; it need not be grammar-valid):
  rotation      the whole hand about the palm normal: every facing and every base position by one angle (15 deg steps,
                our facing grid -- continuous angles are not representable)
  scale         base y by s_y, base z by s_z, every link length by s_l, each U(0.8, 1.2); lengths snapped to 5 mm
  shear         y += a * z, z += b * y, a, b ~ U(-0.1, 0.1)
  translate     every base by U(-10, 10) mm per axis
  jitter (0.3)  one small nudge: one finger's facing +-15, one link +-5 mm, or one tilt +-15
  tip delete (0.1)  one finger loses its last joint (at least one joint stays)
"""
from __future__ import annotations

import copy
import math

import numpy as np


def augment(design: dict, rng: np.random.Generator) -> dict:
    d = copy.deepcopy(design); F = d["fingers"]
    a = int(rng.integers(24)) * 15
    ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
    sy, sz, sl = rng.uniform(0.8, 1.2, size=3)
    shy, shz = rng.uniform(-0.1, 0.1, size=2)
    ty, tz = rng.uniform(-10, 10, size=2)
    for f in F:
        y, z = float(f["y"]), float(f["z"])                       # facing: from +z toward +y; rotate (z, y) by a
        z, y = z * ca - y * sa, z * sa + y * ca
        y, z = y * sy, z * sz
        y, z = y + shy * z, z + shz * y
        f["y"], f["z"] = int(round(y + ty)), int(round(z + tz))
        f["facing"] = (int(f["facing"]) + a) % 360
        for j in f["joints"]:
            if j["length"] > 0:
                j["length"] = int(min(60, max(15, round(j["length"] * sl / 5) * 5)))
    if rng.random() < 0.3:
        f = F[int(rng.integers(len(F)))]; k = int(rng.integers(3))
        if k == 0:
            f["facing"] = (f["facing"] + int(rng.choice([-15, 15]))) % 360
        elif k == 1:
            j = f["joints"][int(rng.integers(len(f["joints"])))]
            if j["length"] > 0:
                j["length"] = int(min(60, max(15, j["length"] + int(rng.choice([-5, 5])))))
        else:
            f["tilt"] = int(min(60, max(0, f["tilt"] + int(rng.choice([-15, 15])))))
    if rng.random() < 0.1:
        cand = [f for f in F if len(f["joints"]) >= 2]
        if cand:
            cand[int(rng.integers(len(cand)))]["joints"].pop()
    return d
