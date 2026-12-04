# Calibration audit of the 7 non-Wuji vendor hands (1 Dec 2026)

**Question (user):** is v14's poor zero-shot transfer to every vendor hand except Wuji a calibration error, i.e. do the
calibrated hands look different to the policy than an equivalent grammar hand would, beyond genuine geometry?

**Setup:**
- Policy: v14/k5_allf gen 12, sampled actions.
- Evaluator: the one-scene evaluator `experiments/30nov_evals/zero_shot_multi.py`, wrapped by `eval_variants.py` (same
  metrics, plus observation patches and clamp statistics).
- Fixed and unfixed variants always share a run.
- Noise: SEM about 0.02-0.03 goals/ep at 200 episodes per hand (0.07 for Wuji).
- Hands are the calibrated ones (`<h>_left_uniform_handonly_canoncmount`; Shadow, SHARPA `_canonmount`).
- Test variants are new files under `debug_outputs/calibration_audit/assets/`, loaded by path. No registered asset or
  shared code was changed.

## Bottom line

- **No sign, frame or observation calibration error was found.** The joint tokens of every calibrated vendor hand match
  its grammar replica:
  - joint axes and +q directions (flexion curls to the grasp side; thumbs curl toward the fingers);
  - joint order;
  - finger directions;
  - palm frame (right-handed, palm facing down, same height, pen at the same offset).
- **Two vendor-specific issues are real.**
  1. **LEAP's ±60 deg finger abduction.** The grammar's is ±30 deg. Clipping it to ±30 deg helps vendor LEAP in both runs
     (+0.09, +0.06), and widening the exact replica's to ±60 deg costs it 0.04-0.09 in three runs.
  2. **SHARPA's URDF uses a restricted variant**: finger MCP_AA ±2 deg (the vendor MJCF: ±20 deg), thumb CMC_AA
     -20..+7.5 deg (MJCF ±20 deg). This is a fidelity bug, but restoring the ranges gives no transfer gain (0.00 -> 0.00).
- **Everything else tested made no difference beyond noise:** palm-thickness observation, finger masses, Tesollo fingertip
  points, abduction clips on other hands.
- **Tesollo, XHand and Dex3 fail on their exact replicas too** (0.00-0.01), so their problem is body plan / kinematics
  the policy has not learned, not calibration.
- **Allegro's vendor URDF beats its replica** (0.14-0.22 vs 0.03-0.05), so its geometry helps rather than hurts.
- **Limits (the coordinator's question):** swapping grammar / narrow / wide vendor limits on exact replicas changes little
  except LEAP's wide abduction.
  - Almost no vendor limit is collision-driven: only Shadow's finger abduction (±20 deg; neighbours collide at ±22).
  - The policy constantly pushes joints into these mechanical stops, above all hyper-extension (it commands the grammar's
    -30 deg on fingers that stop at 0 deg). That costs Wuji nothing: Wuji is the only vendor hand that can hyper-extend.
  - Experiment 6 widened the stops on six hands and changed nothing beyond noise. Hitting these stops is not what blocks
    transfer.

## Results by hypothesis (goals/ep; fixed vs unfixed in the same run)

| # | hypothesis | hands | before -> after | verdict |
|---|---|---|---|---|
| E1 | palm_extents observation OOD (vendor palms 34-64 mm thick vs the grammar's 20 mm) -> set to 20 mm | all 8, 100 eps | Wuji 1.24 -> 1.05, LEAP 0.11 -> 0.16, Allegro 0.22 -> 0.18, Tesollo 0.13 -> 0.08, others 0 -> 0 | **no** (noise) |
| E1 | Tesollo fingertip point 15 mm short of the tip mesh -> last link lengthened 15 mm | Tesollo | 0.13 -> 0.02 | **no** (worse) |
| E2 | heavy fingers: uniform density over vendor convex hulls makes LEAP / Allegro / Tesollo / XHand fingers 140-215 g vs ~90 g grammar (2x gravity torque, same 0.5 N.m cap) -> scaled to <= 90 g | 4 hands + SHARPA, 200 eps | LEAP 0.09 -> 0.09, Allegro 0.19 -> 0.19, Tesollo 0.09 -> 0.08, XHand 0 -> 0 | **no** |
| E2 | SHARPA restricted abduction (±2 deg) -> MJCF ±20 deg (and + mass fix) | SHARPA | 0.00 -> 0.00 (0.00) | fidelity bug, **no transfer gain** |
| E3 | LEAP finger abduction ±60 deg vs the grammar's ±30 deg -> clip to ±30 deg | LEAP, 200 eps | 0.08 -> **0.17**; all joints at replica limits 0.14 | **yes, partly** |
| E3 | ... the reverse: exact replica with LEAP's vendor limits | LEAP replica | 0.23 -> 0.19 (all vendor limits), 0.18 (abduction ±60 only) | consistent |
| E4 | exact replicas, grammar / vendor-narrow / vendor-wide limits | Allegro | 0.03 / 0.04 / 0.05 (vendor 0.22) | limits don't matter |
| E4 | | LEAP | 0.28 / 0.24 / 0.19 (vendor 0.09) | wide abduction costs |
| E4 | | Tesollo | 0.00 / 0.01 / 0.01 (vendor 0.08) | replica fails regardless |
| E4 | | XHand | 0.00 / 0.00 / 0.00 (vendor 0.00) | replica fails regardless |
| E4 | finger abduction clipped to ±30 deg on every hand | LEAP / Tesollo / XHand / Wuji | 0.09 -> 0.15 / 0.08 -> 0.12 / 0 -> 0 / 1.11 -> 1.03 | LEAP yes; others noise |
| E5 | repeat | LEAP replica grammar vs wide; Tesollo abd ±30 | 0.25 vs 0.19; 0.07 -> 0.09 | LEAP confirmed; Tesollo noise |
| E6 | DIAGNOSTIC: hyper-extension stops (vendor flexion lower limit 0 deg vs the grammar's -30, commanded on 36-74% of steps) -> widened to -30 | XHand / Tesollo / Dex3 / Allegro / Shadow / SHARPA, 200 eps | 0.00 -> 0.00 / 0.10 -> 0.08 / 0.01 -> 0.00 / 0.18 -> 0.21 / 0.03 -> 0.02 / 0 -> 0 | **no**: the stops do not explain the failures |

The LEAP gap decomposes into limits and geometry:
- vendor 0.08-0.12 -> 0.15-0.17 with abduction ±30 deg (limits: about half of the gap);
- the exact replica is 0.23-0.28 (geometry: the rest; LEAP's fingers are 36 mm wide vs the replica's 25 mm, and its
  palm collider protrudes 18 mm on the grasp side).

## What was checked per hand (static, CPU; `dump_obs.py`, `tip_check.py`, `collision_geometry.py`)

- **Palm frame** (`obs_dump.json`): every hand det +1, grasp normal straight down, the palm centre at the same height,
  the pen 135 mm below along the normal.
- **Joint tokens** (`tokens.txt`): `joint_origin` / `joint_axis` / `joint_link_vec` per joint at rest match each replica
  in direction, sign, order and finger direction.
  - Real geometry differs: Allegro's first joint is a twist about the finger, LEAP's MCP motors are offset, Shadow's
    knuckles sit at the top of a long palm (l = 53 mm).
  - Dex3's thumb points out of the palm at rest (its thumb_1 range -35..60 deg cannot lay it in the palm plane):
    genuine hardware.
- **Joint limits vs vendor sources** (`unified_commercial_hands/<h>/vendor_left`): identical for LEAP, Dex3, Shadow,
  Tesollo, XHand and Wuji.
  - Allegro's thumb joint_12 is re-zeroed by 15 deg, origin rotated consistently (make_uniform.py).
  - SHARPA differs from its vendor MJCF: our URDF descends from `kuka_sharpa_description/
    iiwa14_left_sharpa_adjusted_restricted.urdf` (finger MCP_AA ±0.03491 rad vs MJCF ±0.3491; thumb CMC_AA
    -0.3491..0.1309 vs ±0.3491).
- **Fingertip points:**
  - Within 3-9 mm of the tip mesh's distal end on all hands except Tesollo (15 mm short; tested, no gain).
  - LEAP's 15 mm lateral tip offset is genuine: its tip mesh itself sits 18 mm to the side of the joint line.
- **Dynamics:** stiffness, damping, armature, effort, velocity, friction and density are identical across every vendor,
  grammar and replica spec.
  - Masses differ through hull volume. Finger masses in g: Wuji 53-67, Shadow 35-79, SHARPA 54-123, Dex3 73-91,
    grammar ~90, XHand 69-183, Tesollo 142-187, LEAP 156-180, Allegro 138-214.
  - Tested (E2): no effect.
- **Self-collision filtering:** palm vs the first two links of each finger plus parents and children, as for grammar
  hands; nothing interpenetrates at rest.
- **Observation-level:** `palm_extents` is out of distribution (vendor 34-64 mm thickness, grammar always 20 mm). Tested
  (E1): no effect.
- **Eval / env pipeline:** resets are clipped to the -30..90 deg range intersected with the joint limits (since 15 Nov).
  The all-fingers gate is not in the eval env. Actions map the fixed -30..90 deg range around each hand's default pose,
  clamped to the real limits.

## Joint limits: collision-driven? Does the policy push into them? (`limits_collision.py`, `e5_clamp_table.txt`)

**Sweep** (each joint swept past its vendor limit to the grammar's end; convex hulls, so this errs toward
collision-driven):
- **Collision-driven:** only Shadow FFJ4 / MFJ4 / RFJ4 / LFJ4 (±20 deg; collide with the neighbour at ±22 deg).
- **NOT collision-driven** (mechanical / actuator stops):
  - every flexion lower stop: 0 deg on XHand, Shadow, SHARPA, Dex3 and Tesollo's MCPs; -10..-13 Allegro;
    -18..-29 LEAP (grammar: -30; Wuji -60);
  - Allegro's ±27 deg base twist and thumb ranges;
  - Tesollo's abduction ranges;
  - XHand index bend ±10 deg;
  - Shadow THJ3 ±12 deg, THJ2 ±40 deg, LFJ5 0..45 deg;
  - SHARPA MCP_AA ±2 deg and thumb CMC_AA -20..+7.5 deg.

**Clamp statistics** (v14 gen 12, 800 steps x 200 envs per hand): share of joint-steps whose raw target is past the real
limit (mean over joints; top joints):
- **Wuji 15.7%:** thumb cmc_flex 51% past upper, cmc_abd 43%, thumb ip 35%; at the stop up to 22%. Transfers anyway.
- **LEAP 1.7%:** abduction j8 / j4 12% / 10% past +60 deg.
- **Allegro 8.5%:** thumb joint_13 36% past upper, at the stop 18%.
- **Dex3 25%:** thumb_0 67% past +60; thumb_2 47% below 0.
- **Tesollo 11%:** lj_dg_5_1 86% past +60, at the stop 49%.
- **XHand 21%:** index bend 58% past +10; index joint2 52% below 0; thumb bend 43% below 0.
- **Shadow 34%:** RF / MF J1-J2 60-74% below 0 deg, at the stop 7-30%; THJ3 63% below -12; LFJ5 71% past 45.
- **SHARPA 42%:** finger MCP_AA past ±2 deg 60-95%, at the stop 45-80%; thumb CMC_AA 83% past +7.5, at the stop 45%.

So the policy does drive hard into non-collision stops, above all hyper-extension, on every hand. Wuji transfers despite
16% clamped joint-steps.

## Recommended fixes (ranked)
1. **LEAP: clip finger abduction to ±30 deg in the calibrated asset** (or report both). It is the one calibration-level
   change with a repeatable gain (+0.06-0.09). The better long-term fix is training-side: randomise each grammar joint's
   limits (abduction ±20-60 deg, flexion lower stop 0 to -30 deg) so the policy stops relying on the grammar's exact
   stops.
2. **SHARPA: rebuild from the vendor MJCF ranges** (finger MCP_AA ±20 deg, thumb CMC_AA ±20 deg). Fidelity only; no
   transfer gain today.
3. **No change** to signs, palm frames, palm centres, tokens, fingertip points, dynamics or masses: tested, not the
   problem.
4. **Remaining gaps are body plan / geometry,** not calibration:
   - Tesollo, XHand and Dex3 fail on exact replicas too;
   - LEAP keeps a ~0.08 geometry gap (bulky fingers and palm);
   - Allegro's vendor geometry outperforms its replica.

   These argue for v15's broader training distribution (narrow fans, curl-dominant hands, cross-section randomisation)
   and joint-limit randomisation, not further URDF calibration.

## Files

**Scripts** (`experiments/01dec_calibration_audit/`):

| file | what |
|---|---|
| `dump_obs.py` | rest-pose observations per hand |
| `tip_check.py` | fingertip points vs tip meshes |
| `collision_geometry.py` | collider extents in the palm frame |
| `make_variants.py` | test assets |
| `eval_variants.py` | one-scene eval with patches and clamp statistics |
| `limits_collision.py` | joint sweeps past the vendor limits |

**Outputs** (`debug_outputs/calibration_audit/`):

| file | what |
|---|---|
| `obs_dump.json`, `tokens.txt` | dumped observations and per-joint tokens |
| `e1_thickness_tipext.json`, `e2_mass_aa.json`, `e3_leap_limits.json`, `e4_limits.json`, `e5_clamp_evals.json`, `e6_hyper30.json` | eval results |
| `e5_clamp.json`, `e5_clamp_table.txt` | clamp statistics |
| `limits_collision.json` / `.log` | sweep results |
| `assets/` | test variants |

`e4_clamp.json` has wrong per-joint labels (wrist offset); use `e5_clamp.json`.

## Collision meshes vs the token chain (1 Dec evening; the user's hypothesis for Dex3 / SHARPA)

**Verdict: not the blocker for Dex3 or SHARPA.** Giving them grammar-like colliders leaves both at a handful of goals per
100 episodes. The same swap more than doubles Wuji.

- **Kinematics** (`token_motion_check.py` / `.json`): finite-difference fingertip motion matches joint_axis x (tip - origin)
  within 1% / 0.6 deg on all 8 vendor hands, at rest and at random poses (= the grammar controls); every link_vec lands
  on the next joint or the pad. Tokens represent the kinematics exactly.
- **Meshes vs segments** (`mesh_vs_chain.py` / `.json`): median centroid offset 0-3 mm except LEAP (9.4). Outliers:
  Dex3 index/middle proximal links 12 mm palm-side; SHARPA pinky-CMC link 36 mm off a 10 mm segment.
- **Causal test** (`make_capsule_variants.py`, assets in `debug_outputs/calibration_audit/assets/`): every finger link's
  collider -> one capsule along its token segment (r 10 mm; 9.4 SHARPA, 9.6 Wuji to clear neighbours), tip bodies
  stripped, palm / visuals / inertials / limits / pads unchanged, tokens verified identical. One scene, 100 eps per hand,
  sampled (`results_collider_test.json`). Goals in 100 episodes (share lifted >= 2 cm):

| hand | v14 gen 21 | v15 gen 9 |
|---|---|---|
| Dex3 original | 8 (0.57) | 5 (0.37) |
| Dex3 capsules | 9 (0.68) | 1 (0.26) |
| Dex3 capsule tips only | 9 (0.65) | 5 (0.24) |
| SHARPA original | 3 (0.14) | 0 (0.06) |
| SHARPA capsules | 3 (0.34) | 0 (0.02) |
| SHARPA pinky CMC locked | 2 (0.14) | 0 (0.03) |
| Wuji original | 398 (0.99) | 85 (0.99) |
| Wuji capsules | **893** (1.00) | 108 (0.96) |

- Dex3 and SHARPA: within noise of the originals (0-9 goals). SHARPA lifts the pen more often with capsules under v14
  (0.14 -> 0.34) but still does not score. Its failure is after the lift, not the reach. The pinky-CMC lock changes nothing,
  as on 30 Nov with gen 10.
- Wuji: capsules 2.2x under v14 (398 -> 893 goals), small gain under v15 (85 -> 108). Shell shape matters for a hand the
  policy already controls; it does not unlock hands it cannot.

## 2 Dec: capsule fingers on every vendor hand -- how much of Wuji's lead is finger shape? (`results_capsule_all.json`)
Same builder (make_capsule_variants.py; LEAP = the abd30 asset), one scene, 100 eps per hand, sampled actions.

| hand | v14 g25 orig -> capsule | v15 g12 orig -> capsule | closest tip (v14, orig) |
|---|---|---|---|
| Wuji | 6.14 -> **14.46** | 1.13 -> 1.39 | 14.6 mm |
| LEAP | 0.60 -> **1.14** | 0.32 -> 0.53 | 21.3 mm |
| Allegro | 0.75 -> **1.07** | 0.68 -> **1.00** | 17.6 mm |
| Tesollo | 0.13 -> 0.24 | 0.15 -> **0.53** | 28.6 mm |
| Shadow | 0.19 -> 0.21 | 0.06 -> 0.06 | 23.0 mm |
| XHand | 0.01 -> 0.01 | 0.14 -> 0.07 | 41.7 mm |

Verdict: grammar-like shells help every hand the policy can already grasp with (LEAP, Allegro, Tesollo: about 1.5-3.5x),
not Shadow or XHand. But Wuji's lead survives identical capsules (14.5 vs ~1 on Allegro / LEAP), so finger SHAPE is
a multiplier, not the reason Wuji is special -- kinematics / scale / mass are. XHand's tips never get within ~40 mm of
the pen (a reach failure, like Dex3 / SHARPA).

## 2 Dec: finger mass with today's policies (`results_mass90_g25.json`)
Fingers capped at 90 g (grammar weight; make_variants.py mass90), v14 g25 / v15 g12, 100 eps: Allegro 0.78 -> 0.70,
LEAP 0.59 -> 0.59, Tesollo 0.15 -> 0.22, XHand 0.03 -> 0.02 (v14); v15 likewise unchanged. Mass is not Wuji's edge
(matches E2 with the gen-10 policy). Left: kinematics / scale (Wuji's finger lengths, joint spacing, reach 133 mm).

## 2 Dec: hands scaled uniformly to Wuji's reach, 133 mm (`make_scale_variants.py`, `results_scale133.json`)
| hand (k) | v14 g25 orig -> scaled | v15 g13 orig -> scaled | closest tip v14 |
|---|---|---|---|
| Allegro (0.71) | 0.77 -> **1.34** | 0.66 -> **1.16** | 18.0 -> 16.3 |
| LEAP (0.73) | 0.78 -> **1.12** | 0.34 -> **0.81** | 21.8 -> 20.3 |
| XHand (0.82) | 0.00 -> **0.22** (lift 2% -> 53%) | 0.18 -> 0.17 | **42.8 -> 23.1** |
| Tesollo (0.83) | 0.14 -> 0.17 | 0.30 -> 0.42 | 28.9 -> 25.8 |
| SHARPA (0.83) | 0.02 -> 0.05 | 0.03 -> 0.08 (lift 45% -> 65%) | 18.8 -> 18.2 |
| Shadow (0.87) | 0.30 -> 0.24 | 0.08 -> 0.13 | 22.1 -> 21.2 |
| Dex3 (1.08, up) | 0.00 -> 0.00 | 0.05 -> 0.05 | 21.5 |
Verdict: size is a second multiplier (~1.5-2.4x on Allegro / LEAP; it rescues v14 on XHand, whose tips otherwise stay
43 mm from the pen) -- like shells, not the whole story: scaled Allegro / LEAP (1.1-1.3) are still far below Wuji (6).
v15 already reaches XHand at full size (tip 25 mm), consistent with its niches covering XHand's body plan.
