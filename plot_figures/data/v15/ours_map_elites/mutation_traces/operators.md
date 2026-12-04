# Mutation operators (v15 "ours" run, grammar v10)

Source: `hand_sampler/grammar/v3_ops.py` (the operators), `hand_sampler/grammar/v3.py` with `configure("v10")` (the grids
and validity rules), and `experiments/30nov_v15_evo/coevolve_v15e.py` (how the search uses them). The docstring at the
top of `v3_ops.py` quotes the older v3 grids (20 mm, 30 deg, 30/40/50 mm links). This run used the v10 values below.

## A design

A hand has 2 to 6 fingers on a flat palm. Each finger has:
- a base position `(y, z)` on the palm, on a 5 mm grid;
- `facing`, the direction it points in the palm plane, on a 15 deg grid;
- `tilt`, 0 to 60 deg, allowed only on a 1-DOF base whose first joint is an abduction;
- `roll` about its own length, on a 15 deg grid;
- 2 to 4 hinge joints. Each joint has an `axis` (azimuth, elevation) in degrees and a `length`, the link after it:
  15 to 60 mm in 5 mm steps, or 0 mm for the first joint of a knuckle pair.

The base type is one of:
- `kn1dof`: a single first joint;
- `knFA`: a 0 mm flexion joint, then abduction at the same point;
- `knAF`: abduction, then flexion at the same point.

Every grammar hand uses one base type for all its fingers. A finger's last joint is always a flexion. A joint other than
the last may be skewed (its axis off flexion or abduction) or a twist.

Every joint is one actuated motor, so motors = total joints. Joint ranges: flexion -30..90 deg, abduction, roll and
twist -30..30 deg. A skew joint takes the range of whichever kind it is nearest. The policy itself sees all joints on
one fixed -30..90 deg range.

## The operators

Each operator lists its candidate moves, tries up to 64 of them in random order, and returns the first child that is
valid. Valid means it passes the grammar rules with the mutant slack (`v3.valid(child, mutant=True)`), keeps 2 mm
clearance between fingers, and differs from the parent. The child is then re-centred: the whole hand is shifted by
whole millimetres so the palm's centroid sits at the origin. Because of that shift, the `(y, z)` in an `add_finger`
edit is the spot before re-centring.

| operator | `edit` (the move tuple) | what it does |
|---|---|---|
| `move_finger` | `[i, dy, dz]` | moves finger i's base one 5 mm grid step in y or z |
| `turn_finger` | `[i, ±15]` | changes finger i's facing by ±15 deg |
| `tilt_finger` | `[i, ±15]` | changes finger i's tilt by ±15 deg, within 0..60 (only on a 1-DOF base with an abduction first) |
| `length` | `[i, j, L]` | sets link j of finger i to the next or previous length on the 15..60 mm grid (never a knuckle's 0 mm link) |
| `kind` | `[i, j]` | switches joint j of finger i between flexion and abduction. A non-knuckle base joint instead cycles flexion -> abduction -> twist. Never a knuckle joint. Tilt resets to 0 if the base is no longer an abduction |
| `add_finger` | `[i, y, z]` | copies finger i (its joints, links and tilt) to a free grid spot (y, z), 20 to 100 mm from the palm centre, at the same angle to the outward direction. At most 6 fingers |
| `remove_finger` | `i` | removes finger i. At least 2 fingers remain |
| `add_joint` | `[i, pos, kind, L]` | inserts a flexion or abduction joint at position `pos` of finger i (after the base or knuckle), carrying a new L mm link. At most 4 joints per finger |
| `remove_joint` | `[i, j]` | removes joint j of finger i and its link. At least 2 joints remain. Never a knuckle joint |
| `roll_finger` | `[i, ±15]` | rolls finger i ±15 deg about its own length. Every joint axis turns with it |
| `skew` | `[i, j, az, el]` | sets the axis of joint j of finger i one 30 deg step off its current direction, in azimuth or in elevation (abs(el) <= 60, or to or from a twist at ±90). Never the last joint, never a knuckle's first joint |
| `base_type` | `"kn1dof"` / `"knFA"` / `"knAF"` | switches every finger's base together. 1-DOF to knuckle: the first joint becomes the co-located pair (+1 joint; a 4-joint finger drops its last). FA <-> AF: the pair's axes swap. Knuckle to 1-DOF: the 0 mm joint is removed (a finger left with 1 joint gets a 30 mm link appended) |
| `width` | `w` | no moves under v10 (v6 only). It never fires in this run |

## How the search uses them

This is `coevolve_v15e.search`, run once per generation after training:

1. **Fit the value function** V(d) on that generation's labels: goals per episode for the 4,096 designs just trained.
2. **Mutate.** Run K = 5 rounds. In each round, every current archive member (about 10.7k) gets each operator applied
   once, so each parent has at most 12 children per round (one per operator that has a valid move).
3. **Filter.** Children that duplicate any design seen before are dropped. Children whose MAP-Elites cell is not one of
   the 1,071 feasible v15 cells are also dropped (they are counted in `round_RR_offmap.json`).
4. **Score.** V(d) is predicted for every remaining child. These are the `pred` values in the round logs.
5. **Select.** Every cell keeps its top `per_cell` = 10 by V(d), old members and new children together
   (`child_margin_std` = 0, so a child needs no lead over the members). `admitted` in a round log means the child was
   among its cell's 10 at the end of that round. A later round can still push it out.
6. After round 5, a **turnover cap** applies: at most 3 new members per cell (`max_new_per_cell`), and the rest of the
   cell is refilled with the old members ranked highest by V(d). The survivors make the next archive (`archive.json` of
   gen g+1, about 3,213 new designs per generation), and only these get URDFs built under `hands/`.
7. **Next training sample.** 4,096 designs are drawn across cells in equal shares, taking the top of each cell by V(d).
   This is `manifest.json` of gen g+1.

The children of one round are the parents of the next. A design's `parent` can therefore be a child from an earlier
round of the same search, which never entered the archive. Those intermediates exist only in the round logs, and the
lineage folders rebuild them from the logged design.

Searches 0 to 3 ran while every label was still about 0 (the shared policy had not learnt to score yet), so V(d) was
nearly flat. Search 0 admitted 1,791 new designs, search 1 admitted 107, and searches 2 and 3 admitted none. Steady
turnover of about 3,213 new designs per generation starts with search 4.
