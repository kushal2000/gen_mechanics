# Calibrating vendor hands to the grammar (3 Dec 2026)

**Goal:** present a vendor hand to the policy exactly as the grammar would present the same physical hand.

**What may change:** representation only, meaning conventions.

**What may not change:** the physical hand, meaning its embodiment.

## The rules

**P1. Never change the embodiment.**
- Do not change joint axes, joint origins or link lengths (the kinematic chain).
- Do not change collision geometry or the number of fingers.
- Locking a joint is an embodiment change. It is allowed only where the grammar cannot represent the hand (more than 4 joints on a finger, a passive or coupled joint). Every lock must be declared.

**P2. Conventions come from the grammar's own definitions, one rule for every hand.**
- Each convention is computed from the hand's geometry alone.
- It is applied identically to all 8 hands, with no per-hand constants.

| Convention | Grammar definition (`hand_sampler/grammar/v3.py`) | Vendor rule |
|---|---|---|
| Palm centre / wrist mount | area centroid of the convex hull of the finger bases; the root (wrist) is there | same hull centroid of each finger's first actuated joint; n on the base plane (`make_fb.py`) |
| Palm frame | n = plate normal (grasp side), l = finger direction | keep the calibrated axes (a base-plane fit is pulled 15–22° by low thumbs) |
| Joint signs | +q flexes toward the grasp side; +q spread toward +w | flip axis and limits where needed (`make_canon.py`) |
| Joint zero (rest) | q = 0 is the finger straight along its facing (tilt out of the plate allowed) | q = 0 is the vendor pose where that finger's chain is straight; re-zero only joints whose 0 is not straight |
| Dynamics | shared gains, torque, speed, density and friction | the same values (`_uniform`) |
| Collision filtering | joint neighbours are filtered; designs have clearance at rest | filter joint neighbours plus every body pair that already overlaps at rest; a vendor's own validated filter list (SimToolReal's SHARPA list) is acceptable evidence |
| Palm-thickness observation | 20 mm plate | the grammar value, with hull extents for width and length |

**P3. Joint limits are the hand's real mechanical range.**
- Use the vendor's unrestricted range.
- Remove clamps added for non-physical reasons, such as SimToolReal's ±2° SHARPA spread (a hardware-safety restriction).
- Do not impose the grammar's −30…90° on every joint. That was tested on 3 Dec: the 8-hand mean fell from 1.15 to 0.95, because spread joints were driven into neighbours and Wuji lost its real PIP and thumb range.

**P4. Validate geometrically, never with transfer scores.**

Every convention is checked with a test that does not run the policy:
- the finite-difference Jacobian check of joint tokens;
- the +q / −q pose-sign images;
- palm-centre residual of 0;
- the rest-overlap audit;
- per-joint reach / dead-window tables.

A transfer score may *suggest* where a convention is wrong. A fix is accepted only if it can be stated as a general rule (P2 or P3) and is re-applied to all 8 hands.

**P5. Per-hand choices are tuning, not calibration.**

These go in the paper as ablations only, never in the headline:
- a thumb rest angle picked per hand (SHARPA CMC_FE re-zeroed at 55°);
- vendor-specific gains (SimToolReal's SHARPA gains);
- any per-hand constant chosen by score.

**P6. Disclose.** Report transfer both as-is and under the calibrated set, and list every change per hand.

## Today's changes against the rules

| Change | Rule | Status |
|---|---|---|
| Finger-base palm centre (SHARPA +25 mm, Shadow +29 mm, others 0–9 mm) | P2 | adopt |
| SHARPA finger spread ±2° → ±20° (vendor URDF) | P3 | adopt |
| SHARPA collision filters = SimToolReal's list | P2 (validated list) | adopt |
| Rest-overlap filters (Shadow thumb base / proximal, fingertip sensor bodies) | P2 | adopt |
| Grammar −30…90° limits on every joint | violates P3 | rejected (also hurt: 1.15 → 0.95) |
| SHARPA thumb rest re-zeroed at 40 / 55 / 70° | P5 (per-hand, chosen by score); also violates P2 (zero ≠ straight) | ablation only |
| Self-collisions off | changes physics for every hand | diagnostic only |
| Locks: pinky CMC (Shadow, SHARPA), thumb CMC_FE (Shadow), thumb CMC_AA (SHARPA) | P1 exception (more than 4 joints per finger) | keep, declared; the 5-joint thumb is a separate (v17) question |

## Still open
- **Joint-zero audit (P2), done 3 Dec:** `viz_zero_pose.py` → `debug_outputs/recentre_03dec/zero_pose_all.png`. All 8 hands' long fingers are straight at q = 0, so no re-zeroing is needed. A link-to-link bend metric read 34–79° on LEAP and Tesollo, but those are offsets of the joint origins, not bends.
  - Thumbs at q = 0 point in different directions: in the palm plane (Allegro, LEAP, Tesollo, XHand), at about 45° (Shadow, SHARPA, Wuji), or toward the pen (Dex3).
  - In the grammar that direction is the thumb's facing, which is part of the embodiment (P1), so it stays.
- **Coupled or passive joints:** check each vendor URDF for mimic tags.
