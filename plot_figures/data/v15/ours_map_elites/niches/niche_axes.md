# v15 niche axes in plain words

Source: `experiments/30nov_v15_seed/niches_v15.py` (the code the v15 driver imports) and
`experiments/30nov_v15_plan/NOTES.md`. Every axis is computed from the design at rest.

Cell name: `f{fingers}_{identity}_{spread}_{prehension}_{size}_{base}`, for example
`f5_modular_s120_balanced_mid_kn1dof`, which is the human-like cell: Wuji and Tesollo sit here.

The full grid is 5 × 3 × 4 × 3 × 3 × 3 = 1,620 combinations. There are 1,512 cells, because the 108 two-finger
"modular" combinations are not cells: two digits are either one type, which is uniform, or two types, which is mosaic.
1,071 of the 1,512 cells are feasible (`debug_outputs/coevolve/v15/evo_feasible_cells.json`). The 441 impossible cells
are of two kinds:

- curl combined with a co-located knuckle: the knuckle puts an abduction joint on every digit, so the hand can't be ≥ 80%
  flexion hinges;
- spread > 240° with 2 or 3 fingers.

The human-like value on each axis is marked with ★.

## fingers: `f2` … `f6`
The number of digits (fingertips): 2, 3, 4, 5★ or 6.

## identity: digit identity (serial repetition vs specialisation)
A digit's "type" is its joint sequence: each joint's axis relative to the digit's own roll, with signs folded so that
mirror images match. Link lengths, placement, facing and tilt are ignored. Two digits are the same type when every joint
matches.

| value | meaning |
|---|---|
| `uniform` | all digits are identical (one type) |
| `modular`★ | a module of identical digits, at least max(2, n/2) of them, plus specialists such as a thumb. All 8 commercial hands are modular |
| `mosaic` | no such module: the digits are mostly different from each other |

## spread: `s60` / `s120` / `s240` / `s360`
Spread = 360° − the largest angular gap between the digits' in-palm directions (base → pad), seen face-on on the palm.

| value | range | in words |
|---|---|---|
| `s60` | ≤ 60° | narrow row: all digits point roughly the same way (Shadow 45°, SHARPA 50°) |
| `s120`★ | 60–120° | human-like: a row of fingers plus an opposing thumb (Wuji 70°, LEAP 89°, XHand 91°, Tesollo 101°, Allegro 110°) |
| `s240` | 120–240° | wide fan, or two opposed groups (Dex3 180°) |
| `s360` | > 240° | wrap-around: digits all round the palm |

Designs crowd the upper edge of each bin, because wider spread scores better. So read `s60` as "~60°", `s120` as
"~120°", and so on.

## prehension: `curl` / `balanced` / `steer`
Hinge share = the fraction of all joints that are parallel (within the angle grid) to their digit's last joint. That
last joint is a flexion, so the hinge share measures how much of the hand curls and how much steers.

| value | hinge share | in words |
|---|---|---|
| `curl` | ≥ 0.8 | almost every joint curls the digit; few or no sideways (abduction / twist) joints (XHand, Dex3) |
| `balanced`★ | 0.5–0.8 | curling joints plus some steering joints at the base (6 of 8 commercial hands) |
| `steer` | ≤ 0.5 | at least half the joints steer the digit sideways or twist it |

## size: `tiny` / `mid` / `large`
Max reach = the largest fingertip distance from the palm centre at rest (edges at 120 and 175 mm,
`coevolution/evolution/descriptors_v3.REACH_EDGES`).

| value | reach | in words |
|---|---|---|
| `tiny` | < 120 mm | smaller than any commercial hand |
| `mid`★ | 120–175 mm | human-sized (Dex3 123, Wuji 133, Shadow 153, SHARPA 160, XHand 162) |
| `large` | > 175 mm | LEAP (182), Allegro (188) and larger |

Designs crowd the 120 and 175 mm edges too. Ten best designs measure exactly 120.0 or 175.0 mm after rounding.

## base: base type (joint consolidation at the knuckle)
The hand's majority over digits (grammar hands use one type for all digits). From `hand_sampler/grammar/v3.base_type`.

| value | meaning |
|---|---|
| `kn1dof`★ | 1-DOF bases: each joint sits on its own link, with no co-located 2-DOF knuckle (6 of 8 commercial hands) |
| `knFA` | a co-located 2-DOF knuckle, 0 mm apart: flexion first, then abduction (SHARPA's majority) |
| `knAF` | a co-located 2-DOF knuckle: abduction first, then flexion, like a universal-joint MCP (Shadow) |

## Commercial hands' cells
Measured from their URDFs on 30 Nov (`experiments/30nov_v15_plan/analysis/niche_space_v15.json`):

| hand | cell |
|---|---|
| Wuji, Tesollo | `f5_modular_s120_balanced_mid_kn1dof` |
| LEAP, Allegro | `f4_modular_s120_balanced_large_kn1dof` |
| XHand | `f5_modular_s120_curl_mid_kn1dof` |
| Shadow | `f5_modular_s60_balanced_mid_knAF` |
| SHARPA | `f5_modular_s60_balanced_mid_knFA` |
| Dex3 | `f3_modular_s240_curl_mid_kn1dof` |
