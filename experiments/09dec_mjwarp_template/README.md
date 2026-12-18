# 9 Dec: the template scene in MuJoCo Warp (prototype)

Started 9 Dec 2026, not committed. The question: CoEvolve restarts Isaac in a new SLURM job every generation, because
PhysX reads collider shapes and link frames from USD once, when the simulation starts playing (Isaac Lab's own
`randomize_rigid_body_scale` raises once the sim plays and refuses articulations outright). Can the 29 Oct template
scene (`multi:template:`, `29oct_template_scene/`) run in MuJoCo Warp with each world's hand switchable at any reset,
in the same process, with nothing recompiled?

For the 100 random grammar hands, yes. One compiled model holds all of them. A hand is 24 per-world model rows.
Switching worlds to other hands is writing their rows (0.43 ms for 10% of 24,576 worlds) plus a masked reset and a
forward, 8 ms in all, and a switched world then simulates its new hand to float32 roundoff of that hand compiled
alone. The process, the CUDA graph and anything a learner holds carry on.

This is the simulator only: no pen, no task, no policy. Physics is MuJoCo's, not PhysX's.

## How a hand becomes rows (`mj_template.py`)

- **The tree** is `common/robots/template_robot.py`'s, unchanged: the set's `SlotGrid` (5 rigid + 2 moving finger
  slots of 5), the 6-joint dummy wrist, palm, palm section: 43 bodies, 42 joints, plus a free slab and the table.
  `grammar_set.py` builds the TemplateRobots exactly as `test_template_robot.py` does.
- **Collider slots.** MJWarp shares the tree, the geom types and the collision masks (`geom_contype`,
  `geom_conaffinity`) across worlds, so every body gets a fixed number of slots per kind, the most any body of its role
  holds in the set: palm 6 boxes + 2 meshes, section 2 boxes + 1 mesh, every finger slot 1 box + 1 capsule
  (`collider_caps`). A hand fills its slots. An unused slot is a 0.1 mm geom whose per-world `geom_margin` is -1 m:
  MuJoCo 4 adds the two geoms' margins and keeps a contact only if `dist < margin + gap`, so it never touches
  anything. That is the per-world stand-in for "no collider". (MJWarp also drops a mesh geom from a world whose
  `geom_dataid` is -1 there: an alternative for mesh slots, not used here.)
- **One mesh table.** Every hand's spec carries all 255 palm and section hulls, in one order, as vertices only.
  Given faces, MuJoCo builds the collision graph and polygons only for meshes the model's own geoms use, and those
  shared tables then differed between hands; the audit caught it.
- **Each hand compiled on the CPU** (`compile_hand`, about 80 ms with `put_model`). MuJoCo computes its inertial
  frames, bounding volumes and mass-derived constants (`body_subtreemass`, `*_invweight0`, `actuator_acc0`) as for any
  standalone model, so nothing is recomputed at reset (no `set_const`).
- **The audit** (`HandBank`): every hand's `put_model`, all 618 Model fields compared across the 100. 24 differ, every
  one per-world in MJWarp (its field spec starts with `*`): `body_pos`, `body_quat`, `body_mass`, `body_inertia`,
  `body_ipos`, `body_iquat`, `body_subtreemass`, `body_invweight0`, `dof_invweight0`, `dof_armature`, `jnt_axis`,
  `jnt_range`, `geom_size`, `geom_pos`, `geom_quat`, `geom_aabb`, `geom_rbound`, `geom_dataid`, `geom_margin`,
  `geom_rgba`, `actuator_ctrlrange`, `actuator_acc0`, `qpos0`, `qpos_spring`. One shared field differs, `dof_length`;
  only sleeping reads it, and sleeping is off (asserted). The bank stacks the 24 as `[hands, ...]` on the GPU.
- **`TemplateSim`**: `put_model(base, batch_sizes={those 24: nworld})`. `reset(mask, hand)` copies each masked world's
  rows from the bank in place (the CUDA graphs keep reading the same arrays), then `reset_data(mask)` and `forward`,
  each a CUDA graph. A control step is 4 x `mjw.step`, one graph. Warp and torch run on separate streams, so every
  graph launch waits on torch's stream and torch then waits on it (events, no host sync).
- **The scene** (`SceneCfg`): palm down on the wrist over a table, a 10 x 14 x 3 cm slab under the hand. The wrist
  base is lifted per hand so its lowest point at home clears the slab by 1 cm (`body_pos` of `wrist_base` and the
  slab's `qpos0`: per-world rows too). The drive is every spec.json's (stiffness 3.0, damping 0.0775, armature 0.00058,
  effort 0.5 N m, friction 0.5). The robot is gravity-compensated, as `author_template.py` disables gravity on it.
  1/240 s, 4 substeps per 60 Hz control step, implicitfast, Newton.
- **Ghosts.** template_robot's ghosts (1e-6 kg, 1e-6 kg m^2) are replaced by 1e-9 kg, 1e-12 kg m^2, and ghost joints
  get 1 kg m^2 of armature (see Findings).
- **One shared exclusion**: palm vs the base link of every moving finger slot. A no-cut hand's finger hung off the
  ghost section touches the palm at its base. Isaac filters that pair per hand; here exclusions are shared, so the
  pair is excluded for every hand, cut hands included (no measurable effect on the sampled cut hands; below).

## Results (RTX 6000 Ada, portal-compute-04; `results/check.json`, `results/bench.json`)

`check.py`: 16 sample hands (`coarse_s0_000` and `_026` from the Isaac equivalence table, then one per finger count
and cut), 2 worlds each. Commands are `equivalence.py`'s: 0.8 sin(0.15 t + 0.7 j) on the hand's j-th joint, wrist
held. "Alone" is the hand's template model compiled by itself, one world.

| check | result |
|---|---|
| partial reset, 16 of 32 worlds onto other hands: each world's rows are its hand's bank rows | bit for bit |
| the 16 untouched worlds: rows, qpos, qvel, warm start across that reset | bit for bit unchanged |
| one control step from the alone run's states (12 per world, 32 worlds), batched vs alone | 1.1e-6 rad, 1.4e-4 rad/s |
| the alone model rerun from the same states (the floor) | 1.1e-6 rad, 6.2e-5 rad/s |
| negative control: a neighbour's rows in every world | 0.20 to 0.89 rad, 76 rad/s |
| busiest world | 19 contacts, 81 constraint rows (buffers: 96, 512) |

One-step checks, not trajectories: in a batch, contact order follows GPU atomics, so it varies run to run, and the
contact-rich hands amplify that roundoff. The same batch run twice differs by up to 1.21 rad over 2 s (0 of 32 worlds
bit-identical); the alone model run twice, by 0.34 rad. Switched worlds vs alone over 2 s: 0.41 rad, inside that
spread. `opt.deterministic` did not help: in mujoco_warp 4.0.1 `DeterminismType.CONTACTS` is declared but read
nowhere, contacts came out in a different order and the solved accelerations differed by 6e-5 one substep later. At
4,096 worlds the deterministic mode cannot allocate its scatter buffers either (2.5e9 slots needed, 2^31 allowed).

**Ghosts: the template vs the hand's own topology** (no ghost links, joints or unused slots), from the template's
states, mapped by joint name. One step is the model difference; the 2 s columns are the Isaac table's metric, chaos
included.

| hand | fingers, cut | one step, median / max (rad) | 2 s joints, max / mean (rad) | 2 s links, max / mean (mm) |
|---|---|---|---|---|
| coarse_s0_000 | 6, yes | 5e-8 / 2e-7 | 0.122 / 0.0013 | 7.9 / 0.15 |
| coarse_s0_026 | 6, no (6th on the ghost section) | 1e-5 / 2e-5 | 0.001 / 0.0000 | 0.2 / 0.01 |
| coarse_s0_007 | 4, yes | 6e-8 / 9e-3 | 0.240 / 0.0112 | 35.1 / 1.31 |
| coarse_s0_001 | 6, yes | 6e-9 / 1e-7 | 0.790 / 0.0080 | 57.4 / 0.94 |
| the other 12 | 2 to 6 | at most 1.3e-6 / 3e-6 | 0.000 to 0.283 | 0.0 to 24.4 |

`coarse_s0_007`'s maximum is one transition of 12 (step 110), after which the two models hold 7 and 5 contacts: a
contact at its threshold, which float32 roundoff through the two different trees switches on in one and not the
other. On the CPU (float64) the same hand agrees to 9e-10 rad per step over all 120 steps. For reference, the Isaac
equivalence table had 0.068 / 0.003 rad on `000` and 0.41 / 0.009 rad on `026`.

**Throughput** (`bench.py`): env steps per second, one 60 Hz control step = 4 substeps of 1/240 s, Newton capped at
100 iterations (capping at 10 changed nothing: it converges sooner).

| worlds | template, 100 hands | template, 1 hand | `000`'s own topology | switch 10% of worlds (rows alone) | build the batched model |
|---|---|---|---|---|---|
| 4,096 | 395k | 592k | 1.03M | 2.0 ms (0.43 ms) | 0.4 s |
| 8,192 | 458k | 628k | 1.16M | 3.1 ms (0.44 ms) | 0.7 s |
| 16,384 | 471k | 631k | 1.12M | 5.6 ms (0.43 ms) | 1.3 s |
| 24,576 | 480k | 620k | 1.10M | 8.1 ms (0.43 ms) | 1.9 s |

Adding a hand to the bank: 81 ms (CPU compile + `put_model`). Switching every world costs the same as 10%: the
`forward` after `reset_data` runs over all worlds. Not comparable one to one with Isaac's 250k sim fps for the same
100 hands on the same GPU model: different engine, timestep, solver and scene (no pen, no arm). One hand through the
template is 1.8x slower than through its own topology (48 dofs and 83 geoms per world against `000`'s 32 and 31), and
100 different hands cost another 1.3x against one.

## Findings that may hold for the Isaac template too (measured in MuJoCo only)

- **Ghost inertia is not negligible.** `VIRTUAL_LINK_INERTIA` = 1e-6 kg m^2, and a real finger link's smallest
  principal inertia in this set is at least 5.4e-6 kg m^2, median 1.8e-5; up to five ghosts hang off a finger. With
  template_robot's ghosts the template's one-step dynamics differed from the hand's own by ~1e-4 rad (CPU, contacts
  off); at 1e-9 kg, 1e-12 kg m^2 by ~1e-9 rad.
- **The ghost palm section flexes.** It is locked by a soft joint limit and carries a real finger on 8 of the 100
  hands; `coarse_s0_026` differed by 5.7e-3 rad per step, even at the stiffest stable limit (time constant 2 dt).
  Armature 1 kg m^2 on ghost joints brought it to 1e-5 (armature adds inertia only to the ghost joint's own
  coordinate, so the palm is no heavier).
- **Half the hands overlap themselves at home.** In 49 of 100 hands (own topology, joints at 0), links that Isaac
  does not filter overlap: 47 pairs are links k and k+2 of one finger, 11 a finger link and the palm; median depth
  21.5 mm, at most 33 mm. Their geometry is template_robot's, which matches the converter's capsules (cylinder length
  plus 2r), so Isaac very likely starts these hands in self-contact too.

## Limits

- Fixed per set: the slot grid and collider slots (a hand that needs more is refused, as `hand_set` refuses one now),
  joint types (all hinges), collision filters, `nconmax` / `njmax`.
- **New palms need a model rebuild.** The mesh table is shared, so a hand bringing new palm meshes means
  `put_model` + `make_data` + the graphs again: 0.4 to 1.9 s, in process (a generation's children can go in at once).
  Not implemented here: `TemplateSim` is built for a fixed bank.
- No joint velocity limits (PhysX has them; MuJoCo has none).
- Contact parameters are MuJoCo's defaults, not tuned to the Isaac scene.

## Files and how to run

Any Python with mujoco 4.0.1, mujoco-warp 4.0.1, warp 1.20 and torch, with this repo on `PYTHONPATH` (I used
codesign-gym's `.venv`). Importing `isaacsimenvs` takes ~40 s here; Kit is never booted.

    PYTHONPATH=$PWD python experiments/09dec_mjwarp_template/check.py    # audit, exactness, ghosts
    PYTHONPATH=$PWD python experiments/09dec_mjwarp_template/bench.py    # throughput and switch costs

- `mj_template.py`: `SceneCfg`, `compile_hand`, `HandBank` (with the audit), `Sim`, `TemplateSim`
- `grammar_set.py`: the 100 grammar hands as TemplateRobots on their set's grid
- `check.py`, `bench.py`; `results/check.json`, `results/bench.json`
