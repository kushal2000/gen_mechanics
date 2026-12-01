"""Calibration audit (1 Dec 2026): what the v14 policy observes at rest for each calibrated vendor hand, its grammar
replica and grammar designs, one Isaac scene (multi:finger), one env per hand, fingers at their default pose (no reset
randomisation). Dumps per hand: the observation fields (raw, before clamping), the palm frame in the world, the joint
limits / home / action range, the fingertips, and the joint slot / finger layout -> debug_outputs/calibration_audit/obs_dump.json

    .venv_isaacsim/bin/python experiments/01dec_calibration_audit/dump_obs.py --hands <refs...> --out <json>
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/14nov_analyze_v4")]
import zero_shot_commercial as zs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", nargs="+", required=True)
    ap.add_argument("--policy", default="v14/k5_allf:12")
    ap.add_argument("--out", default="debug_outputs/calibration_audit/obs_dump.json")
    args = ap.parse_args()
    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([]); la.headless = True
    app = AppLauncher(la).app  # noqa: F841
    try:
        import torch
        from omegaconf import OmegaConf
        import isaacsimenvs  # noqa: F401
        from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
        from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
        from isaacsimenvs.inhand_olympics import observations as O
        pol = zs.resolve(args.policy)
        env_d = OmegaConf.to_container(OmegaConf.load(zs.hydra_cfg(pol["train_run"])), resolve=True)["env"]
        for k in ("observation_space", "state_space", "action_space"):
            env_d.pop(k, None)
        refs = [zs.hand_ref(h) for h in args.hands]
        cfg = InHandOlympicsEnvCfg(); cfg.from_dict(env_d)
        cfg.hand.robot_spec = "multi:finger:" + "+".join(refs); cfg.scene.num_envs = len(refs)
        cfg.reset.stagger_initial_episodes = False; cfg.reset.table_safe = True
        cfg.reset.finger_pos_fraction = 0.0
        cfg.log.group_stats = cfg.log.design_stats = False
        env = InHandOlympicsEnv(cfg)
        env.reset()
        captured = {}
        orig = O.build_observations

        def grab(e):
            out = orig(e)
            return out
        # recompute the raw fields the same way build_observations does (its dict before stacking)
        import inspect
        src = inspect.getsource(O.build_observations)
        assert "fields = {" in src
        fields = _fields(env, O)
        palm = env.robot.data.body_state_w[:, env.palm_body]
        from isaaclab.utils.math import quat_mul, matrix_from_quat
        palm_rot = quat_mul(palm[:, 3:7], env.palm_frame_quat)
        R = matrix_from_quat(palm_rot)                                   # columns: n, w, l in the world
        hand_of = env.hand_of_env.long().tolist()
        hs = env.hand_set
        res = {}
        for e, h in enumerate(hand_of):
            spec = hs.specs[h]
            slots = list(hs.joint_slots[h])
            d = {"ref": refs[h], "env": e, "slots": slots,
                 "joint_names": list(spec.hand_joint_names),
                 "palm_R_world": R[e].tolist(),
                 "palm_centre_world": (fields["ee_pos"][e]).tolist(),
                 "pen_pos": env.pen_pose()[0][e].tolist(), "pen_rest_height": float(env.pen_rest_height),
                 "joint_lower": env.joint_lower[e].tolist(), "joint_upper": env.joint_upper[e].tolist(),
                 "act_lower": env.act_lower[e].tolist(), "act_upper": env.act_upper[e].tolist(),
                 "home": env.joint_home[e].tolist(), "joint_pos_raw": env.robot.data.joint_pos[e].tolist(),
                 "perm_lab_to_canon": env.perm_lab_to_canon.tolist() if hasattr(env.perm_lab_to_canon, "tolist") else None,
                 "fingertips_world": env.fingertips()[e].tolist()}
            for k in ("joint_pos", "joint_origin", "joint_axis", "joint_link_vec", "joint_enabled", "palm_extents",
                      "keypoints_rel_ee", "prev_action_targets", "palm_keypoints", "fingertip_pos_rel_palm"):
                d[k] = fields[k][e].tolist()
            res[refs[h]] = d
        out = REPO / args.out; out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))
        print(f"[dump] {len(res)} hands -> {out}", flush=True)
    except Exception:
        import traceback; traceback.print_exc()
    os._exit(0)


def _fields(env, O):
    """build_observations' field dict, re-run with the stacking step cut off (the function returns the stacked dict)."""
    import types
    src = __import__("inspect").getsource(O.build_observations)
    body = src.split("    clamp = env.cfg.obs.clamp_abs_observations")[0] + "    return fields\n"
    ns = dict(O.__dict__)
    exec(compile(body, "build_fields", "exec"), ns)
    return ns["build_observations"](env)


if __name__ == "__main__":
    main()
