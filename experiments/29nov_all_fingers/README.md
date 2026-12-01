# All-fingers gate on the me_grids campaign (29 Nov 2026)

`allfingers_env.py` and `train_allfingers.py` are Kushal's, copied unchanged from `origin/2026-11-14-v5` @ `b50e18e1`
(`experiments/28nov_all_fingers/`). The rule: a hand with X fingers must use all X. No goal counts, and no keypoint
progress is paid, unless every finger (the whole finger, joint to joint to pad) has been within `ALLF_DIST` of the pen's
surface at some point in the last `ALLF_WINDOW` seconds. Approach reward, penalties and terminations are unchanged.

`olympics_allfingers.sub` is `experiments/oct_2026_experiments/12oct_inhand_olympics/olympics_sapg_mlp.sub` with only the
entry point and env id swapped. `arm.sh` uses it when `TRAIN_SUB` points here; the gate's settings (`ALLF_ON`,
`ALLF_DIST`, `ALLF_WINDOW`, `ALLF_GUIDE`) pass through the environment.
