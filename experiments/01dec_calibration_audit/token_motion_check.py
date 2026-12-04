"""Do the joint tokens follow the real (simulated) fingers when they MOVE? (1 Dec 2026; the user's hypothesis: Dex3 / SHARPA
fail because their joint-axis representation does not match the URDF / collision bodies.)

The calibration audit checked tokens only at the rest pose. A token expressed in the wrong body's frame (e.g. a fixed
joint merged on import, an axis given in a rotated joint frame) is right at rest and wrong as soon as a joint bends.
Test, per hand, at the rest pose and at random poses:
  * Jacobian check: nudge each enabled joint by dq; the simulator moves the fingertips. The tokens predict the
    displacement of the most-moved tip as  joint_axis x (tip - joint_origin) * dq  (all in the palm frame, as observed).
    Report the relative error |measured - predicted| / |measured| and the angle between them.
  * Link check: joint_origin + joint_link_vec should land on another joint's origin or a fingertip (the link's end).
Grammar designs from the training archive are the control (their tokens are exact by construction).

    .venv_isaacsim/bin/python experiments/01dec_calibration_audit/token_motion_check.py [--poses 6] [--dq 0.02]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/14nov_analyze_v4")]

VENDOR = ["wuji2_left_uniform_handonly_canoncmount", "allegro_left_uniform_handonly_canoncmount",
          "leap_left_uniform_handonly_canoncmount_abd30", "tesollo_left_uniform_handonly_canoncmount",
          "xhand_left_uniform_handonly_canoncmount", "dex3_left_uniform_handonly_canoncmount",
          "shadow_left_uniform_handonly_canonmount", "sharpa_left_uniform_handonly_canonmount"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", type=int, default=6, help="envs per hand: env 0 rest, the rest random poses")
    ap.add_argument("--dq", type=float, default=0.02)
    ap.add_argument("--grammar", nargs="*", default=[
        "debug_outputs/coevolve/v14/k5_allf/hands/g0012r05_041318/g0012r05_041318.spec.json",
        "debug_outputs/coevolve/v14/k5_allf/hands/g0018r05_001313/g0018r05_001313.spec.json"])
    ap.add_argument("--policy", default="v14/k5_allf:19", help="whose training env config to replay")
    ap.add_argument("--out", default=str(REPO / "experiments/01dec_calibration_audit/token_motion_check.json"))
    a = ap.parse_args()
    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([]); la.headless = True
    app = AppLauncher(la).app

    import torch
    from omegaconf import OmegaConf
    import zero_shot_commercial as zs
    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    from isaacsimenvs.inhand_olympics.observations import build_observations  # noqa: F401
    from isaacsimenvs.inhand_olympics import observations as O

    hands = VENDOR + [str(REPO / g) for g in a.grammar]
    p = zs.resolve(a.policy)
    env_d = OmegaConf.to_container(OmegaConf.load(zs.hydra_cfg(p["train_run"])), resolve=True)["env"]
    for k in ("observation_space", "state_space", "action_space"):
        env_d.pop(k, None)
    cfg = InHandOlympicsEnvCfg(); cfg.from_dict(env_d)
    cfg.hand.robot_spec = "multi:finger:" + "+".join(zs.hand_ref(h) for h in hands)
    cfg.scene.num_envs = a.poses * len(hands)
    cfg.reset.stagger_initial_episodes = False
    cfg.log.group_stats = cfg.log.design_stats = False
    env = InHandOlympicsEnv(cfg)
    env.reset()
    dev, N = env.device, env.num_envs
    hoe = env.hand_of_env.long()
    perm = env.perm_lab_to_canon
    lo, hi = env.joint_lower_hand, env.joint_upper_hand            # canonical, per env
    en = env.joint_enabled.bool()
    n_slot = en.shape[1]
    g = torch.Generator(device="cpu").manual_seed(0)
    u = torch.rand(N, n_slot, generator=g).to(dev)
    q_can = lo + (hi - lo) * (0.15 + 0.7 * u)                      # random poses inside the limits
    rest = torch.zeros(N, dtype=torch.bool, device=dev)
    for h in range(len(hands)):
        rest[torch.nonzero(hoe == h)[0]] = True
    q_can = torch.where(rest.unsqueeze(1), torch.clamp(torch.zeros_like(q_can), lo, hi), q_can)
    q_can = torch.where(en, q_can, torch.zeros_like(q_can))
    q_full0 = env.robot.data.joint_pos.clone()

    def set_pose(qc):
        q = q_full0.clone(); q[:, perm[len(perm) - n_slot:]] = qc      # hand slots follow the arm's
        env.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        env.scene.write_data_to_sim(); env.sim.forward(); env.scene.update(dt=0.0)

    def tokens():
        palm = env.robot.data.body_state_w[:, env.palm_body]
        centre_w = O.apply_local_offset(palm[:, 0:3], palm[:, 3:7], env.palm_center_offset, (N,))
        palm_rot = O.quat_mul(palm[:, 3:7], env.palm_frame_quat)
        ee = centre_w - env.scene.env_origins
        ones = torch.ones(N, 1, device=dev)
        _, origins, _ = O.joint_link_geometry_obs(env, centre_w, palm_rot, env.scene.env_origins, ones)
        link_rot = env.robot.data.body_state_w[:, env._joint_link_body_ids, 3:7]
        axis = O.rotate_into(palm_rot, O.quat_apply_broadcast(link_rot, env._joint_axis_local))
        lvec = O.rotate_into(palm_rot, O.quat_apply_broadcast(link_rot, env._joint_link_vec_local))
        org = O.rotate_into(palm_rot, origins - ee.unsqueeze(1))
        tips = O.rotate_into(palm_rot, env.fingertips() - ee.unsqueeze(1))
        return org, axis, lvec, tips

    set_pose(q_can)
    org0, axis0, lvec0, tips0 = tokens()
    rel = torch.full((N, n_slot), float("nan"), device=dev); ang = rel.clone(); mag = rel.clone()
    for i in range(n_slot):
        if not bool(en[:, i].any()):
            continue
        qc = q_can.clone(); qc[:, i] = torch.where(en[:, i], qc[:, i] + a.dq, qc[:, i])
        qc = torch.minimum(torch.maximum(qc, lo), hi)
        dq = qc[:, i] - q_can[:, i]
        set_pose(qc)
        _, _, _, tips1 = tokens()
        d_meas = tips1 - tips0                                         # (N, F, 3)
        k = d_meas.norm(dim=-1).argmax(dim=1)                          # the most-moved tip
        rows = torch.arange(N, device=dev)
        dm, tip = d_meas[rows, k], tips0[rows, k]
        dp = torch.cross(axis0[:, i], tip - org0[:, i], dim=-1) * dq.unsqueeze(-1)
        ok = en[:, i] & (dm.norm(dim=-1) > 1e-5)
        e = (dm - dp).norm(dim=-1) / dm.norm(dim=-1).clamp(min=1e-9)
        c = torch.nn.functional.cosine_similarity(dm, dp, dim=-1).clamp(-1, 1)
        rel[:, i] = torch.where(ok, e, rel[:, i]); ang[:, i] = torch.where(ok, torch.rad2deg(torch.acos(c)), ang[:, i])
        mag[:, i] = torch.where(ok, dm.norm(dim=-1) / dq.abs().clamp(min=1e-9), mag[:, i])
    set_pose(q_can)
    # link check: origin + link_vec vs the nearest other joint origin / fingertip
    ends = org0 + lvec0
    cand = torch.cat([org0, tips0], dim=1)
    dist = (ends.unsqueeze(2) - cand.unsqueeze(1)).norm(dim=-1)        # (N, J, J+F)
    eye = torch.zeros_like(dist, dtype=torch.bool); eye[:, torch.arange(n_slot), torch.arange(n_slot)] = True
    validc = torch.cat([en, torch.ones(N, tips0.shape[1], dtype=torch.bool, device=dev)], 1).unsqueeze(1).expand_as(dist)
    link_err = dist.masked_fill(eye | ~validc, float("inf")).amin(-1).masked_fill(~en, float("nan")) * 1000

    res = {}
    for h, name in enumerate(hands):
        for tag, sel in (("rest", rest), ("random", ~rest)):
            m = (hoe == h) & sel
            r, an, le = rel[m], ang[m], link_err[m]
            r, an, le = r[~r.isnan()], an[~an.isnan()], le[~le.isnan()]
            key = Path(name).name.replace(".spec.json", "")
            res.setdefault(key, {})[tag] = {"jac_rel_err_median": float(r.median()) if len(r) else None,
                                            "jac_rel_err_max": float(r.max()) if len(r) else None,
                                            "jac_angle_deg_median": float(an.median()) if len(an) else None,
                                            "jac_angle_deg_max": float(an.max()) if len(an) else None,
                                            "share_joints_err_gt_0.2": float((r > 0.2).float().mean()) if len(r) else None,
                                            "link_end_err_mm_median": float(le.median()) if len(le) else None,
                                            "link_end_err_mm_max": float(le.max()) if len(le) else None}
        # per-slot detail at random poses (median over poses)
        m = (hoe == h) & ~rest
        res[key]["per_joint_random"] = {int(i): [round(float(rel[m, i].nanmedian()), 3), round(float(ang[m, i].nanmedian()), 1),
                                                  round(float(link_err[m, i].nanmedian()), 1)]
                                        for i in range(n_slot) if bool(en[m, i].any())}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{'hand':38s} {'pose':6s} {'jac rel err med/max':>20s} {'angle med/max':>14s} {'>20% joints':>11s} {'link end mm med/max':>20s}")
    for k, v in res.items():
        for tag in ("rest", "random"):
            s = v[tag]
            f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"  # noqa: E731
            print(f"{k:38s} {tag:6s} {f(s['jac_rel_err_median']):>9s}/{f(s['jac_rel_err_max']):<9s} "
                  f"{f(s['jac_angle_deg_median'], 1):>6s}/{f(s['jac_angle_deg_max'], 1):<6s} {f(s['share_joints_err_gt_0.2']):>11s} "
                  f"{f(s['link_end_err_mm_median'], 1):>9s}/{f(s['link_end_err_mm_max'], 1):<9s}")
    print("->", a.out)
    env.close(); app.close()


if __name__ == "__main__":
    main()
