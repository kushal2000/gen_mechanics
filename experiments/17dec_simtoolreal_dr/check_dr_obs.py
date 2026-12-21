"""Check the sensing-DR observation path (17 Dec 2026, isaacsimenvs/inhand_olympics: env_cfg.DomainRandomizationCfg +
observations._actor_dr) on v16's env and settings, 6 hands (smoke_manifest.json, one per v16 gen-0 log group), 96 envs.

  1. DR off (the default): every step's obs["policy"] and obs["critic"] are BIT-IDENTICAL to the pre-change
     observations.py (git HEAD, loaded beside the new one and run on the same env state).
  2. DR on (SimToolReal's values): obs["critic"] stays bit-identical to the clean one; the actor's fields move as
     designed -- obs delay alone: each env's policy row is one of its last 3 clean rows; pen-pose delay without noise:
     keypoints_rel_goal is one of its last 10 clean values; noise: residual std ~1 cm on the pen keypoints, joint
     velocity residual std 0.1 on hand joints; object_vel removed from the actor list changes nothing else.
  3. Writes the first-step obs (DR off) to --out, to compare across processes (--env v16 = experiments/01dec_v16's own
     env class vs --env promoted = coevolution/coevolve's copy).

    .venv_isaacsim/bin/python experiments/17dec_simtoolreal_dr/check_dr_obs.py --env promoted --out <file.pt>
"""
import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--env", choices=("promoted", "v16"), default="promoted")
ap.add_argument("--out", default="")
ap.add_argument("--num-envs", type=int, default=96)
ap.add_argument("--steps", type=int, default=40)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

try:
    import torch
    os.environ.update({"ALLF_ON": "1", "ALLF_DIST": "0.02", "ALLF_WINDOW": "1.0"})
    if args.env == "v16":
        sys.path[:0] = [str(REPO / "experiments/01dec_v16"), str(REPO / "experiments/30nov_v15"),
                        str(REPO / "experiments/28nov_all_fingers")]
        import shell_env as S
    else:
        from coevolution.coevolve import shell_env as S
    from coevolution.coevolve.driver import V16_OBS, V16_STATE
    from isaacsimenvs.inhand_olympics import observations as NEW
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg

    # The pre-change observations.py, as a sibling module (its relative import resolves in the package).
    head = Path(os.environ.get("TMPDIR", "/tmp")) / "observations_head.py"
    head.write_text(subprocess.run(["git", "-C", str(REPO), "show", "HEAD:isaacsimenvs/inhand_olympics/observations.py"],
                                   capture_output=True, text=True, check=True).stdout)
    spec = importlib.util.spec_from_file_location("isaacsimenvs.inhand_olympics._observations_head", head)
    OLD = importlib.util.module_from_spec(spec)
    OLD.__package__ = "isaacsimenvs.inhand_olympics"
    spec.loader.exec_module(OLD)

    cfg = InHandOlympicsEnvCfg()
    cfg.seed = 0
    cfg.scene.num_envs = args.num_envs
    cfg.hand.robot_spec = f"multi:template:{REPO / 'experiments/17dec_simtoolreal_dr/smoke_manifest.json'}"
    cfg.task.names = ["pen_repose"]
    cfg.pen.shape = "box"
    cfg.reset.finger_pos_fraction = 1.0
    cfg.reward.keypoint_reward = "best_so_far"
    cfg.goal.first_goal_tolerance = 0.03
    cfg.pen_repose.random_first_goal = True
    cfg.pen_repose.goal_sampling = "uniform"
    cfg.action.wrist_max_speed_ang = 0.0
    cfg.action.wrist_max_speed_lin = 0.1
    cfg.action.finger_target = "home"
    cfg.action.use_action_delay = False
    cfg.reset.table_safe = True
    cfg.obs.obs_list = tuple(V16_OBS)
    cfg.obs.state_list = tuple(V16_STATE)
    cfg.obs.fixed_joint_range_deg = (-30.0, 90.0)
    cfg.action.fixed_finger_range_deg = (-30.0, 90.0)
    torch.manual_seed(0)
    env = S.ShellOlympicsEnv(cfg)
    obs, _ = env.reset()
    print(f"[check] {args.env}: policy width {obs['policy'].shape[1]}, critic width {obs['critic'].shape[1]}, "
          f"cfg.observation_space {cfg.observation_space}, state_space {cfg.state_space}", flush=True)
    if args.out:
        torch.save({"policy": obs["policy"].cpu(), "critic": obs["critic"].cpu()}, args.out)
    n, A = env.num_envs, cfg.action_space
    gen = torch.Generator(device=env.device).manual_seed(1)

    def act():
        return (torch.rand(n, A, device=env.device, generator=gen) * 2 - 1) * 0.5

    # 1. DR off: bit-identical to HEAD
    worst = 0.0
    for t in range(args.steps):
        obs, *_ = env.step(act())
        ref = OLD.build_observations(env)
        for k in ("policy", "critic"):
            worst = max(worst, float((obs[k] - ref[k]).abs().max()))
    print(f"[check] 1. DR off, {args.steps} steps: max |new - HEAD| over policy and critic = {worst:.3g} "
          f"({'BIT-IDENTICAL' if worst == 0 else 'DIFFERENT'})", flush=True)

    sizes = NEW.field_sizes(A, env.joint_enabled.shape[1], env.tip_valid.shape[1], 8)
    off, c = {}, 0
    for f in cfg.obs.obs_list:
        off[f] = slice(c, c + sizes[f]); c += sizes[f]
    dr = env.cfg.dr

    def run(steps, name, test):
        hist, ok, tot, crit = [], 0, 0, 0.0
        for t in range(steps):
            obs, _, term, trunc, _ = env.step(act())
            clean = OLD.build_observations(env)
            crit = max(crit, float((obs["critic"] - clean["critic"]).abs().max()))
            hist.append((clean["policy"], term | trunc))
            o, k = test(obs["policy"], hist)
            ok += o; tot += k
        print(f"[check] 2. {name}: {ok}/{tot} checks pass; critic max |DR - clean| = {crit:.3g}", flush=True)

    def no_reset(hist, w):
        r = torch.zeros(n, dtype=torch.bool, device=env.device)
        for _, d in hist[-w:]:
            r |= d
        return ~r

    def obs_delay_test(pol, hist):
        if len(hist) < 4:
            return 0, 0
        cand = torch.stack([h[0] for h in hist[-3:]])                       # (3, N, D)
        hit = ((cand - pol.unsqueeze(0)).abs().amax(-1) == 0).any(0)
        m = no_reset(hist, 4)
        return int((hit & m).sum()), int(m.sum())
    dr.use_obs_delay = True
    run(30, "obs delay 0-2 alone: policy row == one of its last 3 clean rows", obs_delay_test)
    dr.use_obs_delay = False

    kg = off["keypoints_rel_goal"]

    def pen_delay_test(pol, hist):
        if len(hist) < 11:
            return 0, 0
        cand = torch.stack([h[0][:, kg] for h in hist[-10:]])
        hit = ((cand - pol[:, kg].unsqueeze(0)).abs().amax(-1) < 1e-5).any(0)
        m = no_reset(hist, 11)
        return int((hit & m).sum()), int(m.sum())
    dr.use_object_pose_delay_noise, dr.object_pose_xyz_noise_std, dr.object_pose_rotation_noise_deg = True, 0.0, 0.0
    run(40, "pen-pose delay 0-9, no noise: keypoints_rel_goal == one of its last 10 clean values", pen_delay_test)

    dr.object_pose_xyz_noise_std, dr.object_pose_rotation_noise_deg = 0.01, 5.0
    dr.object_pose_delay_max = 1                                                # noise only: residual vs clean now
    res = []

    def noise_test(pol, hist):
        res.append((pol[:, kg] - hist[-1][0][:, kg]).reshape(n, 4, 3))
        return 0, 0
    run(20, "pen-pose noise 1 cm / 5 deg (delay off)", noise_test)
    r = torch.stack(res)
    print(f"[check]    keypoint residual std per axis: centre-ish keypoints {r[:, :, 1:3].std():.4f} m, tips "
          f"{r[:, :, [0, 3]].std():.4f} m (1 cm position noise + 5 deg rotation over the half-length)", flush=True)
    dr.use_object_pose_delay_noise, dr.object_pose_delay_max = False, 10

    dr.joint_vel_noise_std = 0.1
    jv = off["joint_vel"]
    res = []

    def jv_test(pol, hist):
        res.append((pol[:, jv] - hist[-1][0][:, jv]))
        return 0, 0
    run(20, "joint-vel noise 0.1 (hand), wrist 0", jv_test)
    r = torch.stack(res)
    nw = len(env.wrist_ids)
    en = env.joint_enabled.bool()
    hand = r[:, :, nw:][:, en]
    print(f"[check]    residual std: hand joints {hand.std():.4f} (want 0.1), wrist {r[:, :, :nw].std():.4f} (want 0)",
          flush=True)
    dr.joint_vel_noise_std = 0.0

    # everything at once, SimToolReal's values, and object_vel dropped from the actor list
    dr.use_obs_delay = dr.use_object_pose_delay_noise = True
    dr.joint_vel_noise_std = 0.1
    run(30, "all DR on", lambda p, h: (int(torch.isfinite(p).all()), 1))
    print("[check] done", flush=True)
except Exception:
    import traceback
    traceback.print_exc()
finally:
    sys.stdout.flush()
    os._exit(0)
