"""Record rollouts for videos: a policy on a few hands, one task at a time, one env per hand, the first --steps steps.

    .venv_isaacsim/bin/python experiments/07nov_me_grids/record_rollouts.py --plan <plan.json> --out <dir> --entry K --task T

plan.json: [{"name", "checkpoint", "train_run", "tasks": [...], "hands": [{"label", "spec"}]}]. Per plan entry and task,
writes <out>/<name>__<task>.json: per hand its label, spec, and per step its joint names and positions, the palm's pose,
the pen's and the goal's pose (env frame, xyzw quaternions) and the goals so far. Sampled actions, as in eval_hands.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--every", type=int, default=2, help="keep one step in this many (60 Hz sim -> 30 fps)")
    ap.add_argument("--entry", type=int, required=True, help="index into the plan (one simulator per process)")
    ap.add_argument("--task", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(REPO))
    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    a, _ = lp.parse_known_args([])
    a.headless = True
    app = AppLauncher(a).app  # noqa: F841

    import torch
    import yaml
    from omegaconf import OmegaConf

    import isaacsimenvs  # noqa: F401
    from coevolution.eval.rl_player import RlPlayer
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for entry in [json.loads(Path(args.plan).read_text())[args.entry]]:
        hydra = next(Path(entry["train_run"]).rglob(".hydra/config.yaml"))
        full = OmegaConf.to_container(OmegaConf.load(hydra), resolve=True)
        man = out / f"{entry['name']}_manifest.json"
        man.write_text(json.dumps({"grid": {"n_rigid": 6, "n_moving": 0, "n_slots": 5},
                                   "hands": [{"id": h["label"], "spec": h["spec"]} for h in entry["hands"]]}))
        ref = f"multi:template:{man}"
        for task in [args.task]:
            dest = out / f"{entry['name']}__{task}.json"
            if dest.exists():
                continue
            env_d = dict(full["env"])
            for k in ("observation_space", "state_space", "action_space"):
                env_d.pop(k, None)
            cfg = InHandOlympicsEnvCfg()
            cfg.from_dict(env_d)
            cfg.hand.robot_spec = ref
            cfg.scene.num_envs = len(entry["hands"])
            cfg.reset.stagger_initial_episodes = False
            cfg.log.design_stats = False
            cfg.task.names = (task,)
            cfg.seed = 0
            env = InHandOlympicsEnv(cfg)
            obs, _ = env.reset()
            acfg = full["agent"]
            acfg["params"]["config"]["multi_gpu"] = False
            acfg["params"]["network"]["robot_spec"] = ref
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
                yaml.safe_dump({"train": acfg}, f)
            player = RlPlayer(obs["policy"].shape[-1], env.action_space.shape[-1], f.name, entry["checkpoint"],
                              device=env.device, sapg_expl_coef=0.0, num_envs=env.num_envs)
            palm = env.robot.body_names.index("palm")
            frames = {h: [] for h in range(env.num_envs)}

            def q4(t):                                     # wxyz -> xyzw
                t = t.tolist()
                return [t[1], t[2], t[3], t[0]]
            with torch.no_grad():
                for step in range(args.steps):
                    if step % args.every == 0:
                        pen_pos, pen_quat = env.pen_pose()
                        for i in range(env.num_envs):
                            o = env.scene.env_origins[i]
                            frames[i].append({
                                "names": list(env.robot.real_joint_names(i)),
                                "q": env.robot.data.joint_pos[i][env.robot.real_slots(i)].tolist(),
                                "palm": (env.robot.data.body_pos_w[i, palm] - o).tolist()
                                        + q4(env.robot.data.body_quat_w[i, palm]),
                                "pen": pen_pos[i].tolist() + q4(pen_quat[i]),
                                "goal": env.goal_pos[i].tolist() + q4(env.goal_quat[i]),
                                "goals": float(env.successes[i])})
                    act = player.get_normalized_action(obs["policy"], deterministic_actions=False)
                    obs, *_ = env.step(act)
            hands = env.hand_of_env.long().tolist()
            dest.write_text(json.dumps({"name": entry["name"], "task": task, "fps": 60 // args.every,
                                        "pen": {"length": cfg.pen.length, "diameter": cfg.pen.diameter},
                                        "rollouts": [{"label": entry["hands"][hands[i]]["label"],
                                                      "spec": entry["hands"][hands[i]]["spec"], "frames": frames[i]}
                                                     for i in range(env.num_envs)]}))
            print(f"[record] {entry['name']} {task}: {env.num_envs} hands, final goals "
                  f"{[fr[-1]['goals'] for fr in frames.values()]}", flush=True)
            env.close()
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
