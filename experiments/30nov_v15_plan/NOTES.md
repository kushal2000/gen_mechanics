# 30 Nov 2026: what to change in v15

Notes from today's analysis of v12 / v13 / v14 and the commercial-hand transfer evals, and the changes they argue
for in the next campaign (v15). Plots are in `plots/`. Numbers are zero-shot goals per episode with sampled actions
unless stated; every campaign is a single run, so treat small differences as noise.

## Where we are

- **v14** = v12 under grammar v10 (finer grids, skewed / twist joints, short base links, 2 mm finger gap). Training,
  gen 11. Own-design score ~1.06 goals/ep at gen 10.
- **v12** (grammar v9) paused at gen 17; **v13** (v12 + memory) stopped at gen 21: memory slowed learning by ~40%
  and did not clearly help transfer.
- A **v15 branch with finger cross-section randomisation** is prepared but has not run
  (`debug_outputs/coevolve/v15/k5_allf_xsec`, code in `experiments/30nov_v15/`).

## Findings

### 1. Vendor transfer was a calibration problem first
Monitors used to score the raw vendor URDFs, which read ~0 for every run. Calibrating two conventions (grammar joint
signs: vendor abduction joints are mirrored; palm body origin at the grammar's palm centre) changes everything. The
Wuji ladder below is the v14 gen-7 policy, 100 episodes per variant:

| Wuji variant | goals/ep |
|---|---|
| raw vendor URDF | 0.00 |
| + grammar joint signs | 0.44 |
| + palm origin at palm centre (calibrated) | **0.65** |
| calibrated, full grammar physical build (`_gram`: grammar-range limits + grammar masses + 20 mm box links + plate palm; confounded, NOT a limits-only test, corrected 1 Dec) | 0.12 |
| calibrated, finger collisions replaced by 20 mm boxes | 0.23 |
| exact replica / v10 replica | 0.30 / 0.55 |

All monitors now report `vendor_cal_mean` (calibrated Wuji, LEAP, Allegro, Dex3, Tesollo, XHand, Shadow, SHARPA).

### 2. v14 transfers more, earlier and more broadly than v12
`plots/transfer_vs_gen_v12_v14.png`, `plots/v12_calibrated_transfer.png`

- Mean over 7 calibrated vendor hands: v14 rises from gen 4 to **0.151 at gen 10**. v12 peaks at 0.140 (gen 14),
  then narrows to mostly Wuji (Allegro and LEAP fall to ~0 after gen 14).
- At matched own-design skill (~1 goal/ep): v14 0.13-0.15 against v12 0.08-0.11. v14 scores on all 7 hands at
  gen 9; v12 is Wuji-dominated.
- v14 gen 10, one-scene evaluator, 100 episodes per hand: Wuji 0.79, Allegro 0.15, LEAP 0.14, Shadow 0.07,
  Tesollo 0.02, XHand 0.01, Dex3 0.00, SHARPA 0.00.
- The likely mechanism is skewed joint axes: 25% of gen-0 designs, 88% of gen-10 trained designs, **96% of the
  top 10%**. Grammar v9 cannot express them.

### 3. Spread niches collapse onto their upper edges (the main problem)
`plots/spread_bin_edge_saturation.png`, `plots/f5_best_per_spread_gen10_top.png`, `plots/f3_best_per_spread_gen10.png`

- Every 4- and 5-finger commercial hand has a spread of **45-110°**: Shadow 45, SHARPA 50, Wuji 70, LEAP 89,
  XHand 91, Tesollo 101, Allegro 110. Dex3 is at 180.
- Wider spread scores better on this task, so inside each bin evolution drives designs to the bin's upper edge.
  In the 0-120 bin: at gen 0, 18% of designs sit at exactly 120° and 63% at ≤ 90°; by **gen 10, 100% sit at exactly
  120° and 0% at ≤ 90°.**
- So by gen 10 the policy trains on no design with a human-like spread, although the niche nominally exists. Best
  5-finger own scores by bin: 1.28 (0-120), 1.40, 1.51, 1.57 (240-360).
- The two widest-spread 5-finger winners are near-identical siblings that straddle the 240° edge.

### 4. Joint count saturates at the grammar maximum
- The best 3-finger designs have 11-12 joints; Dex3 has 7. **0 of the 723** gen-10 trained 3-finger designs have
  ≤ 8 joints, and only 5% of all designs have any 2-joint finger.
- This follows from dropping motor bins in v11: nothing keeps sparse-joint designs. Dex3 transfer is 0.00-0.12.

### 5. Finger shape is fixed and unobserved
- Every grammar link is a 20 × 20 mm square box with a 10 mm-radius capsule tip. Real hands: median width 16-34 mm,
  thickness 14-31 mm, flattened rather than square, tips 14-35 mm.
- On Wuji, boxes in place of the real links halve transfer (0.44 → 0.23). The policy does not observe link shape
  (`joint_link_bbox` exists but is not in the observation list).
- An old quirk: URDF link boxes are rotated by −roll while the joint axes use +roll. It is harmless for square boxes
  only at multiples of 45°.

### 6. Joint ranges: probably not a big factor (corrected 1 Dec)
Grammar: flexion −30..90°, abduction ±30°. Wuji: flexion to −60°, thumb abduction 125°.
- **The earlier evidence was wrong.** "Clipping Wuji to grammar ranges: 0.44 → 0.12" came from the `_gram` variant,
  which also changes masses, links and palm, so it is confounded.
- **The 23-24 Nov limit splits used old near-zero policies** and are uninformative.
- **The user's view:** most vendor limits only prevent obvious self-collisions, which the sim's self-collision already
  enforces.
- **Still worth a clean test:** limits that are NOT collision-driven (hyperextension stops at 0° vs the grammar's −30°;
  narrow thumb ranges such as SHARPA's thumb abduction −20..7.5°). This is queued in the calibration audit (exact
  replicas with grammar vs vendor-narrowed limits, gen 12).

### 7. The policy relies on action noise
- Learned action noise std ≈ 0.47 (log-std −0.76), shared across all joints; that is about ±6.5° of joint-target
  jitter after EMA smoothing.
- With the mean action instead of a sample, own-design score drops only ~10% (1.01 → 0.91), but calibrated vendors
  drop by half or more: Wuji 0.56 → 0.26, LEAP 0.13 → 0.06, Dex3 0.07 → 0.01.

### 8. SHARPA and Shadow
- SHARPA is 0.00 in every configuration. Locking its 5th joints (thumb CMC flexion, CMC abduction or MCP abduction,
  plus the pinky base) does not help; locking only the thumb's CMC abduction gives 0.04.
- On SHARPA the fingertips get within ~25 mm of the pen but the pen rises ≤ 4 mm: it is a grasp failure.
- SHARPA's thumb ranges are narrow: CMC abduction −20..7.5° (27.5° total); IP 0..100° with the rest pose at its
  limit.
- Shadow scores 0.07-0.14 with 5-joint fingers. The policy's 5th joint slot was never trained, so that joint gets an
  untrained command.

## v15 niche space: evolutionary categories (agreed with the user, 30 Nov, one axis at a time)

Each axis is a body-plan trait that evolution varies across animals; one option per axis is human-like (★), and the
niche space is the Cartesian product. Every hand (vendor or grammar) is measured the same way, from its URDF at rest
(`analysis/niche_space_v15.py`; base type from the design for grammar hands).

| Axis | Bins | Evolutionary basis | Commercial hands | v14 gen 10 |
|---|---|---|---|---|
| fingers | 2 / 3 / 4 / 5★ / 6 | digit loss and gain | 3-5 | 2-6 (quota) |
| **digit identity** | uniform / modular★ / mosaic | serial repetition vs specialisation | all 8 modular | uniform 1% (gen 0: 8%), modular 44%, mosaic 55% |
| **spread** | ≤ 60 / 60-120★ / 120-240 / > 240 deg | digits form in a row at one limb tip; wiring economy | Shadow 45, SHARPA 50 (≤ 60); Wuji 70 ... Allegro 110 (60-120); Dex3 180 | ≤ 60: **0%**, 60-120: 8%, 120-240: 69%, > 240: 22% |
| **prehension** | curl / balanced★ / steer | division of labour between steering (base) and curling (distal) joints | 6 balanced; XHand, Dex3 curl | curl **0%**, balanced 85%, steer 15% |
| size | tiny < 120 / mid★ 120-175 / large > 175 mm | grasp scale vs the object | 6 mid; LEAP, Allegro large | 33% each (quota); bins crowd to ~118 / 145 / 181 mm |
| base type | kn1dof / knFA / knAF | joint consolidation (co-located 2-DOF knuckle) | 6 kn1dof; Shadow knAF, SHARPA knFA (majority of digits) | 33% each (quota) |

Definitions:
- **Digit identity:** two digits are the same type if they have the same joint count and order and every joint axis is
  within 20 deg, in the digit's own frame (base → pad, last joint axis), signs folded so mirror images match;
  **lengths ignored** (the user's pick). Types are groups where every pair matches (no chaining), using the fewest groups.
  - uniform = one type;
  - modular = a group of ≥ max(2, n/2) identical digits plus specialists;
  - mosaic = no such group.
- **Spread:** 360 − the largest gap between the digits' in-palm directions (base → pad). Designs crowd each bin's upper
  edge (wider scores better), so the edges set where the populations sit: ~60, ~120, ~240, ~360 deg.
- **Prehension:** hinge share = joints within 20 deg of the digit's last joint axis / all joints. curl ≥ 0.8,
  steer ≤ 0.5. This is a split, not a joint count; the motor axis dropped on 26 Nov stays dropped.

Considered and dropped:
- symmetry: entropy + spread already cover it. Commercial hands are "bilateral minus the thumb", and the thumb emerges
  from a narrow row plus opposition;
- a joints-per-digit axis: it is the motor quota problem again.

Occupancy: 1,512 cells (the product minus 2-finger modular). v14 gen 0 fills 503 (33%), gen 10 266 (18%). The
commercial hands occupy 6 distinct cells, and only 1 gen-10 design sits in any of them (10 at gen 0). Many cells start
empty; the user is fine with a large cell count, and the mutations stay as they are (no new operators). Relevant
existing operators:
- add_finger copies a digit, which builds modules;
- base_type is hand-wide;
- skew is the main module-breaker.

### v15 gen-0 seeds (built 30 Nov)
- **Location:** `debug_outputs/coevolve/v15/seeds_evo`, made by `experiments/30nov_v15_seed/make_seed_v15.py`. The
  design-level cells come from `niches_v15.py`, which agrees 100% with the URDF measurement on v14's 8,192 designs.
- **Size:** 8,792 designs, up to 10 per cell, filling 969 of the 1,071 feasible cells (90%).
- **Impossible cells (441 of 1,512):**
  - curl with a co-located knuckle: the knuckle puts an abduction on every digit;
  - spread > 240° with 2-3 fingers.
- **Checks:** 0 build errors; 0 of 437 URDF re-measurements disagree.
- **train_manifest.json:** 4,096 designs, 1-5 per occupied cell.
- **Where the designs come from:** plain draws 2,787; seed-construction variants (gen 0 only; the mutations are unchanged):
  uniform 2,497, modular 1,415, curl 893, curl+uniform 736, curl+modular 464.
- **Rare traits now present:** spread ≤ 60: 2,105 designs; curl: 1,464; uniform digits: 3,561.
- **Gallery:** `seeds_evo/gallery_selected_cells.png`.

## Proposed v15 changes (priority order)

1. **The niche space above** *(replaces "finer spread bins")*. Targets findings 3 and 4: v14 has no narrow-spread
   (≤ 60) and no curl-dominant hands, and drifts away from uniform digits and symmetric layouts it had at gen 0.
   **Train from scratch** (the user, 30 Nov: "no branching now because we changed so much"): a fresh gen 0 seeded
   across the new cells, a fresh policy, no v14 archive or checkpoint.
2. **Finger cross-section randomisation** *(built and smoke-tested; finding 5)*
   - Copy k of each design gets square width {15, 17, 19, 21, 23, 25} mm (tip radius = width / 2, mass scaled by
     area), capped by the design's finger spacing. Implemented as per-(design, width) variant USDs.
   - 6 copies per design per GPU (24,576 envs / 4,096 designs), so each width once per GPU; fixed per env for the
     generation, not resampled per episode. Spacing-capped designs repeat their widest clearing width.
   - Code: `experiments/30nov_v15/xsection_env.py`. Branch ready: `v15/k5_allf_xsec` (v14 gen-10 policy, gen-11
     designs).
   - Open questions: square vs flattened cross-section (the roll quirk); tip radius tied to width or not.
3. **Keep sparse-joint hands in training** *(finding 4)*
   - Either a coarse joint-density axis (≤ 2.5 joints/finger vs more; 2 bins, less exploitable than the old motor
     bins) or ~10% of each generation's training slots reserved for low-joint designs.
4. **Wider joint ranges in the grammar** *(finding 6)*: e.g. abduction ±45° and flexion −45..90°. Needs a check
   that the archive does not exploit it.
5. **Later: control action noise** *(finding 7)*: cap or anneal the shared log-std so the policy stops relying on
   noise. A learner change; keep it out of the grammar comparison.
6. **Deprioritised:** 5-joint fingers (locking evidence says they are not SHARPA's blocker); twist joints beyond the
   first position (never selected, can be dropped); observing link shape (try only after randomisation).

**How to bundle:** changing one thing per campaign keeps attribution clean. My suggestion: v15 = v14 + finer spread
bins (1). Cross-section randomisation (2) as a separate branch, or added if GPUs are short. 3 and 4 only after 1's
effect is known.

## Running / pending (as of ~21:30)
- `WUJI_finetune` (v14 gen 10 + fresh critic) and `WUJI_scratch` on the calibrated Wuji, 3,000 epochs each, same
  task and settings as v14; queued on 2 GPUs. wandb `wuji_single_30nov`.
- v12 gens 2-7, 9, 11 on calibrated vendors (one-scene evaluator), to complete the v12 curve.
- v14 gen-10 videos: `debug_outputs/coevolve/v14/videos/gen10/` (index: `videos/index/INDEX.md`).

## Does niche coverage predict transfer? (30 Nov)
For each commercial hand, the number of gen-10 trained designs within ≤ 1 / ≤ 2 axes of its cell:
LEAP and Allegro 93 / 561; Wuji and Tesollo 44 / 411; Shadow 41 / 417; Dex3 41 / 290; SHARPA 23 / 357; XHand 1 / 47.

| | predicted | real gen 10 |
|---|---|---|
| top | Allegro ≈ LEAP | Wuji 0.79 ≫ Allegro 0.15, LEAP 0.14 |
| middle | Tesollo ≈ Wuji | Shadow 0.07 |
| bottom | Shadow, Dex3, SHARPA, XHand | Tesollo 0.02, XHand 0.01, Dex3 0.00, SHARPA 0.00 |

Coverage predicts which body plans fail: curl-dominant (XHand, Dex3) and narrow / mixed-base (SHARPA). It does not
predict the order within covered cells: Wuji and Tesollo share a cell but score 0.79 vs 0.02. That gap comes from
hand-specific details, not body plan.

**Blind prediction for gen 11**, written before its one-scene eval came back (Dex3's 0.02 had already been seen, so it
is excluded):
- Wuji highest, 0.6-0.9;
- Allegro, LEAP 0.10-0.25 each;
- Shadow 0.03-0.12;
- Tesollo, XHand, SHARPA ≤ 0.05 each;
- 7-hand mean excluding SHARPA 0.13-0.20.

**Gen 11 actual** (one-scene, 100 episodes per hand): Wuji 1.01, Allegro 0.34, Shadow 0.12, LEAP 0.09, Tesollo 0.05,
Dex3 0.02, XHand 0.01, SHARPA 0.00. The 8-hand mean went from 0.148 to 0.205; the monitor's `vendor_cal_mean` went from
0.133 to 0.190.
- **Ranking: right.** Every hand predicted near zero was near zero.
- **Magnitudes: too low.** Wuji and Allegro came in above their ranges and the 7-hand mean was 0.23, against a
  prediction of 0.13-0.20; the prediction effectively assumed gen 11 = gen 10.
- Lift rates rose on hands still at ~0 goals: Dex3 3 → 21%, Shadow 45 → 72%, Tesollo 18 → 34%.

## Tools added today
- `experiments/30nov_evals/zero_shot_multi.py`: all hands in one Isaac scene, about 4× faster than one hand per
  process; same results format.
- `experiments/29nov_v14/render_episodes.py`: per-finger colours, smoothed camera, `--deterministic`, per-generation
  folders. `index_videos.py` and `compile_gen.py` build the index and compilations.
- `experiments/30nov_sharpa/`: SHARPA spec, calibrated variants and locked-joint variants.
- `experiments/30nov_wuji/`: fresh-critic tool and the Wuji-only training job.
- `experiments/29nov_v10_grammar/gallery_rows.py`: row / top-view design figures (`--top-only`, `--by-kind`).

## Analysis scripts (`analysis/`)
| script | what |
|---|---|
| `hand_descriptors.py` | size / layout descriptors measured the same way for vendor and grammar hands |
| `side_by_side.py` | top views: vendor hand, best v14 design in its niche, v10 replica (`plots/side_by_side_commercial_vs_v14.png`) |
| `digit_entropy_v2.py` | digit types and entropy (structure-only identity, no chaining) |
| `cat1_digit_identity.py` | why digits differ, gen 10 vs commercial |
| `operator_transitions.py` | which mutation operators move designs between identity bins |
| `cat2_symmetry.py`, `symmetry_v2.py` | symmetry (dropped as an axis); layout-only at the knuckles, ladder incl. one-digit-broken |
| `cat3_joint_plan.py` | joints / hinges / steering per digit; hinge share |
| `cat4_spread.py` | URDF-measured spread |
| `niche_space_v15.py` | all six axes; cell occupancy for gen 0 / gen 10 and the commercial cells (`niche_space_v15.json`) |

## Plots
| file | what |
|---|---|
| `transfer_vs_gen_v12_v14.png` | calibrated vendor transfer by generation, v12 vs v14 |
| `v12_calibrated_transfer.png` | v12 per-hand transfer and own-design skill |
| `spread_bin_edge_saturation.png` | spread of trained designs, gens 0 / 5 / 10, against commercial hands |
| `f5_best_per_spread_gen10_top.png`, `f5_best_per_spread_gen10.png` | best 5-finger design per spread bin |
| `f3_best_per_spread_gen10.png` | best 3-finger design per spread bin |
| `v12_archive_diversity.png` | v12 archive occupancy / turnover (cell occupancy is fixed by construction) |
| `replicas_v9_vs_v10.png`, `seeds_sample.png` | v9 vs v10 replicas; v10 seed sample |
| `dex3_urdf_visuals_q0.png` | Dex3 URDF visuals at rest (render sanity check) |
| `side_by_side_commercial_vs_v14.png` | each commercial hand vs the best v14 design in its niche vs its v10 replica, top view by joint kind |
