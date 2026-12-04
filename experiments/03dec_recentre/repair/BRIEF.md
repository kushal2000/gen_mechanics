# Per-hand repair brief (3 Dec 2026)

**Your job:** raise the zero-shot transfer of our evolved-hand policies on ONE commercial hand. Bring it as close as you
can to Wuji, the hand that transfers best. Change only how the hand is *represented*, never its kinematics.

## The task and the policies

**Task.** In-hand pen reorientation. A hand on a translating wrist (palm rotation locked) lifts a pen and turns it to
a sequence of goal orientations. The metric is **goals per episode** (sampled actions, 300 environments). `% >= 1` is
the share of episodes that reach at least one goal.

**Policies.** They were trained only on grammar-generated hands, and none has seen a commercial hand:
- `v16/evo_shell_motor:18` is the main one.
- `v15/evo_xsec:19` is the check.

**What the policy sees and does:**
- **Actions.** Each joint's action maps onto a fixed −30…90° window around the joint's zero, then is clamped to the
  joint's URDF limits.
- **Joint positions.** Observed normalised by the same −30…90° window. The policy does NOT observe limits.
- **Hand shape.** Seen through per-joint tokens (link boxes and joint origins, measured from the URDF at q = 0) and
  the palm extents.
- **Resets.** Fingers are drawn inside (limits ∩ window).
- **Mount.** The wrist/root sits at the palm centre, held over the pen; the pen is 135 mm along the palm normal +n.

**Grammar conventions** (`hand_sampler/grammar/v3.py`):
- q = 0 = every finger straight along its facing, tilted 0–60° out of the palm plate toward the grasp side.
- +q flexes toward the grasp side.
- Flexion joints span −30…90°; abduction and roll joints span ±30°.
- Palm centre = area centroid of the convex hull of the finger bases.

## The rules (the user's own words)

> "rules are that kinematics cant change. just things like rest pose and offsets and joint limit ranges"

**Allowed:**
- **Joint limit ranges.** Widen or narrow them. Limits on vendor URDFs are not real.
- **Rest pose (re-zeroing).** Rotate a joint's `<origin>` about its OWN axis by θ and shift its limits by −θ. This is
  the same kinematics with a different q = 0. Template: `experiments/03dec_recentre/make_rezero_fb.py`.
- **Offsets:**
  - the palm centre / mount point (`make_fb.py`);
  - the palm frame / extents fields in the spec (`palm_keypoints`, `palm_extents_ours`);
  - fingertip pad offsets (`fingertip_offsets`) if they are wrong.
- **Collision filter pairs.** In the spec's `adjacent_links`, only for bodies that already overlap at rest. Declare each
  one.

**Not allowed:**
- joint axes, joint positions, link lengths, collision meshes;
- number of fingers or joints; adding or removing locks;
- dynamics (gains, torque, speed, friction, density: the uniform values stay);
- anything in the env / policy code.

## The positive example: Wuji (`debug_outputs/recentre_03dec/fbf/wuji2_fbf.spec.json`)

Wuji scores 3.03 goals/ep on v16:18 (100% ≥ 1) and 3.43 on v15:19. Every other hand scores 0.4–1.5. Properties
measured today:

- **Limits.** Every Wuji joint's range CONTAINS its grammar kind range:
  - flexion −60…90 (PIP to 120) ⊇ −30…90;
  - abduction ±40 ⊇ ±30;
  - thumb CMC flex −68…74, CMC abd −40…85.

  So every command the policy issues is reachable. No dead window and no unreachable range.
- **Rest pose.** All fingers are straight at q = 0, with tilt out of the plate 0–6°. The thumb lies about 45° in-plane
  (not in the palm plane, not pointing at the pen). The fingers are slightly fanned.
- **Palm centre.** Already at the finger-base hull centroid (re-centring moved it under 9 mm).
- **Collisions.** Few rest overlaps, all filtered. In episodes it pinches the pen near the fingertips and rolls it;
  it does not wrap it in a fist.
- **Sensitivity.** Freezing its spread to ±2° barely hurt (3.05 → 2.74). Giving abduction −30…90 (wrong) halved it
  (2.93 → 1.58), because fingers were driven sideways into each other and episodes reset there.

**Videos** (in `debug_outputs/recentre_03dec/videos/`):
- `wuji_v16g18_ep01_8goals.mp4`
- `side_by_side_sharpa_calibrated_vs_wuji_v16g18.mp4`

Frames can be pulled with cv2, as in earlier scripts.

**Other per-hand facts:**
- Per-joint range tables: run `.venv_isaacsim/bin/python experiments/03dec_recentre/make_grammar_kind_limits.py`, or
  read `debug_outputs/recentre_03dec/gk/*_gk.spec.json`.
- Rest tilts: see `make_rest_tilt.py`.
- Rest overlaps: `experiments/03dec_recentre/rest_overlaps.json`.

## Your baseline

Your hand's starting asset is `debug_outputs/recentre_03dec/fbf/<hand>_fbf.spec.json`, the calibrated set:
finger-base palm centre, real vendor limits, rest-overlap collision filters. The baseline numbers are in your prompt.

A variant with every range = real ∪ grammar-kind range already exists: `debug_outputs/recentre_03dec/gk/<hand>_gk.spec.json`.
Its eval (`gk/results_gk.json`) lands about 15:40.

## Tools

**Evaluate.** Use ONLY this (a shared 3-slot queue on the local GPU, which is used by 7 agents):

    bash experiments/03dec_recentre/repair/run_eval.sh <results.json> <log.txt> <envs> "<policy> [policy]" <spec.json> [spec.json ...]

- Put several variants in ONE call; up to ~8 specs are evaluated together in one scene.
- Screen with 100 envs on `v16/evo_shell_motor:18`.
- Confirm the best 1–2 with 300 envs on `"v16/evo_shell_motor:18 v15/evo_xsec:19"`.
- An eval takes ~5–15 min plus the wait for a slot. Run it with `run_in_background` and wait for the notification.
- Never call `zero_shot_multi.py` directly, and never use `sbatch`.

**Specs.** Every spec is a JSON file; `urdf` is a repo-relative path. Copy the fbf spec and URDF into your folder and
edit the copies. Use absolute mesh paths, as `make_rest_tilt.py` does.

**Look.** The user wants images, not just numbers:
- `experiments/03dec_recentre/viz_zero_pose.py` and `viz_recentre.py`;
- `experiments/02dec_sharpa_kin/fig_human_vs_evolved.py` (`hand_triangles(spec)` gives palm-frame mesh triangles in mm).

**Videos.** Optional, at the end:

    OMNI_KIT_ACCEPT_EULA=YES GENMECH_KEEP_VISUALS=1 .venv_isaacsim/bin/python experiments/29nov_v14/render_episodes.py --run debug_outputs/coevolve/v16/evo_shell_motor --gen 18 --hand <spec.json> --label "<text>" --want 2 --max-episodes 8

The output lands under `debug_outputs/coevolve/v16/videos/gen18/...`; copy it into your folder.

## House rules (strict)

**Writing:**
- Write only in `experiments/03dec_recentre/repair/<hand>/` (scripts) and `debug_outputs/recentre_03dec/repair/<hand>/`
  (assets, results, images, videos).
- Do NOT edit anything under `isaacsimenvs/`, `hand_sampler/`, `coevolution/`, `experiments/30nov_evals/`,
  `experiments/29nov_v14/` or other shared code. Running training jobs import them.
- No git commands that change state: no commit, checkout, branch or worktree.

**Jobs and processes:**
- No `sbatch`, `scancel` or `srun`.
- Kill only processes you started, by exact PID. Never `pkill -f`.
- Keep CPU/memory use modest.

**Method:**
- Be honest. Report every variant you tried, with its numbers, including the ones that failed.
- Seed noise at 300 envs is about ±0.05–0.15 goals/ep, and 100-env screens are noisier, so confirm before claiming.
- Prefer fixes that can be stated as a GENERAL rule (one rule applied to every hand, computed from geometry). Mark each
  fix **GENERAL** (state the rule) or **PER-HAND** (a hack chosen by score).

**Budget:** about 2 hours and at most ~10 eval calls.

## Your final report (under 400 words)

1. A table of the variants: name, what changed, goals/ep, % ≥ 1.
2. The best spec path, with its 300-env numbers on both policies vs baseline.
3. Each change in the best variant, marked GENERAL or PER-HAND.
4. A diagnosis: what about this hand differs from Wuji, with paths to your images (and video if made).

Put the same content in `debug_outputs/recentre_03dec/repair/<hand>/REPORT.md`.
