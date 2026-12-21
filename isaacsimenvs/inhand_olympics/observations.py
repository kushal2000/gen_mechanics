"""Observations, in in-hand reorientation's format (pose_reaching_6d/obs_utils/observations.py): named fields
stacked in ``cfg.obs.obs_list`` order for the actor and ``cfg.obs.state_list`` order for the critic, with the same
names, frames and scalings, built with the same helpers. Joints are in canonical order, wrist (as in-hand's arm)
then hand; quaternions are xyzw in the observation; the palm frame is the canonical one at the palm centre.

Differences from in-hand: the object is the pen, its keypoints 4 points along its long axis (tip to tail, so the
keypoint fields keep in-hand's width of 12); ``keypoints_rel_goal`` is the full 6D residual (goals are poses, not
orientations); ``closest_fingertip_dist`` is per fingertip as there; and ``task_onehot`` is new.

Sensing randomisation (cfg.dr, 17 Dec 2026, SimToolReal's; off by default): the actor's pen fields come from a delayed,
noisy pen pose, its joint velocities get noise and its whole observation a delay (``_actor_dr``); the critic's state
stays clean. The queues live on the env (``_dr_*``), made at the first call and refilled in envs just reset.
"""
from __future__ import annotations

import math

import torch
from isaaclab.utils.math import convert_quat, quat_from_angle_axis, quat_mul

from isaacsimenvs.common.obs_geometry import (
    apply_local_offset, joint_link_geometry_obs, normalize_joint_pos, object_keypoints_rel_joint, quat_apply_broadcast,
    rotate_into,
)
from .goals import keypoints

OBS_LIST = (
    "joint_pos", "joint_vel", "prev_joint_pos", "prev_joint_vel", "prev_action_targets",
    "joint_link_bbox", "joint_lower", "joint_upper", "joint_enabled",
    "keypoints_rel_ee", "keypoints_rel_goal", "object_vel", "palm_extents", "task_onehot",
)
STATE_LIST = OBS_LIST + (
    "object_keypoints_rel_joint", "palm_keypoints", "ee_pos", "ee_rot", "ee_vel", "object_rot",
    "fingertip_pos_rel_palm", "closest_keypoint_max_dist", "closest_fingertip_dist",
    "progress", "successes", "reward",
)


def field_sizes(n_joints: int, n_hand: int, n_tips: int, n_tasks: int) -> dict[str, int]:
    """Width of every field (Kit-free: the spaces are set before the sim exists)."""
    per_joint = dict.fromkeys(("joint_pos", "joint_vel", "prev_joint_pos", "prev_joint_vel",
                               "prev_action_targets"), n_joints)
    return {
        **per_joint,
        "joint_link_bbox": 12 * n_hand, "joint_origin": 3 * n_hand, "object_keypoints_rel_joint": 12 * n_hand,
        "joint_axis": 3 * n_hand, "joint_link_vec": 3 * n_hand,
        "joint_lower": n_hand, "joint_upper": n_hand, "joint_enabled": n_hand, "joint_moving": n_hand,
        "palm_keypoints": 12, "palm_extents": 3,
        "ee_pos": 3, "ee_rot": 4, "ee_vel": 6,
        "object_rot": 4, "object_vel": 6,
        # The twist pen's two objects and their goals: position (env frame) + quaternion (xyzw).
        "pen_pose": 7, "cap_pose": 7, "pen_goal_pose": 7, "cap_goal_pose": 7,
        "keypoints_rel_ee": 12, "keypoints_rel_goal": 12, "keypoints_rel_palm": 12,
        "fingertip_pos_rel_palm": 3 * n_tips,
        "closest_keypoint_max_dist": 1, "closest_fingertip_dist": n_tips,
        "progress": 1, "successes": 1, "reward": 1,
        "task_onehot": n_tasks,
    }


def width(fields, sizes: dict[str, int]) -> int:
    unknown = [f for f in fields if f not in sizes]
    if unknown:
        raise ValueError(f"unknown observation fields {unknown}; known: {sorted(sizes)}")
    return sum(sizes[f] for f in fields)


def build_observations(env) -> dict[str, torch.Tensor]:
    origins = env.scene.env_origins
    perm = env.perm_lab_to_canon
    lower, upper = env.obs_lower_canon, env.obs_upper_canon      # each joint's limits, or obs.fixed_joint_range_deg

    palm = env.robot.data.body_state_w[:, env.palm_body]
    palm_pos_w, palm_rot_body, palm_vel = palm[:, 0:3], palm[:, 3:7], palm[:, 7:13]
    centre_w = apply_local_offset(palm_pos_w, palm_rot_body, env.palm_center_offset, (env.num_envs,))
    palm_rot = quat_mul(palm_rot_body, env.palm_frame_quat)          # canonical palm frame
    ee_pos = centre_w - origins
    ones = torch.ones(env.num_envs, 1, device=env.device)

    pen_pos, pen_quat = env.pen_pose()
    barrel_pos, barrel_quat, cap_pos, cap_quat = env.pen_part_poses()
    kp = keypoints(pen_pos, pen_quat, env.pen_offsets)
    kp_goal = keypoints(env.goal_pos, env.goal_quat, env.pen_offsets)
    bbox, joint_origins, valid = joint_link_geometry_obs(env, centre_w, palm_rot, origins, ones)
    # Each joint's axis and its link (joint -> next joint or fingertip) at the current pose, in the canonical palm frame
    # (2026-11-04: the joint tokens' explicit kinematics, alongside joint_origin)
    link_rot = env.robot.data.body_state_w[:, env._joint_link_body_ids, 3:7]
    enabled = env.joint_enabled.unsqueeze(-1)
    joint_axis = rotate_into(palm_rot, quat_apply_broadcast(link_rot, env._joint_axis_local)) * enabled
    joint_link_vec = rotate_into(palm_rot, quat_apply_broadcast(link_rot, env._joint_link_vec_local)) * enabled
    tips = env.fingertips()

    fields = {
        "joint_pos": normalize_joint_pos(env.robot.data.joint_pos[:, perm], lower, upper),
        "joint_vel": env.robot.data.joint_vel[:, perm],
        "prev_joint_pos": normalize_joint_pos(env.prev_joint_pos_canon, lower, upper),
        "prev_joint_vel": env.prev_joint_vel_canon,
        "prev_action_targets": env.targets[:, perm],
        "joint_link_bbox": bbox,
        # Masked by joint_enabled, not by the box's validity: a multi-hand scene's ghost slot reads the palm's body.
        "joint_origin": rotate_into(palm_rot, joint_origins - ee_pos.unsqueeze(1)) * env.joint_enabled.unsqueeze(-1),
        "joint_axis": joint_axis, "joint_link_vec": joint_link_vec,
        "joint_lower": env.joint_lower_hand, "joint_upper": env.joint_upper_hand,
        "joint_enabled": env.joint_enabled,
        "joint_moving": env.joint_moving,
        "object_keypoints_rel_joint": object_keypoints_rel_joint(kp, joint_origins, palm_rot, ones, valid),
        "palm_keypoints": env.palm_keypoints_canon,
        "palm_extents": env.palm_extents,
        "ee_pos": ee_pos, "ee_rot": convert_quat(palm_rot, to="xyzw"), "ee_vel": palm_vel,
        "object_rot": convert_quat(pen_quat, to="xyzw"),
        "object_vel": torch.cat([env.pen.data.root_lin_vel_w, env.pen.data.root_ang_vel_w], dim=-1),
        "pen_pose": torch.cat([barrel_pos, convert_quat(barrel_quat, to="xyzw")], dim=-1),
        "cap_pose": torch.cat([cap_pos, convert_quat(cap_quat, to="xyzw")], dim=-1),
        "pen_goal_pose": torch.cat([env.goal_pos, convert_quat(env.goal_quat, to="xyzw")], dim=-1),
        "cap_goal_pose": (torch.cat([env.cap_goal_pos, convert_quat(env.cap_goal_quat, to="xyzw")], dim=-1)
                          if env.two_part else torch.zeros(env.num_envs, 7, device=env.device)),
        "keypoints_rel_ee": rotate_into(palm_rot, kp - ee_pos.unsqueeze(1)),
        "keypoints_rel_goal": kp - kp_goal,
        "keypoints_rel_palm": kp - ee_pos.unsqueeze(1),
        "fingertip_pos_rel_palm": tips - ee_pos.unsqueeze(1),
        "closest_keypoint_max_dist": torch.nan_to_num(env.closest_goal_dist, nan=0.0).unsqueeze(-1),
        "closest_fingertip_dist": torch.nan_to_num(env.closest_tip_dist, nan=0.0),
        "progress": torch.log(env.episode_length_buf.float() / 10.0 + 1.0).unsqueeze(-1),
        "successes": torch.log(env.successes + 1.0).unsqueeze(-1),
        "reward": (env.reward_buf * 0.01).unsqueeze(-1),
        "task_onehot": env.task_onehot(),
    }
    clamp = env.cfg.obs.clamp_abs_observations

    def stack(names, src=fields):
        return torch.cat([src[f].reshape(env.num_envs, -1) for f in names], dim=-1).clamp(-clamp, clamp)

    dr = getattr(env.cfg, "dr", None)
    if dr is None or not (dr.use_object_pose_delay_noise or dr.use_obs_delay or dr.joint_vel_noise_std > 0
                          or dr.wrist_vel_noise_std > 0):
        return {"policy": stack(env.cfg.obs.obs_list), "critic": stack(env.cfg.obs.state_list)}
    geom = (palm_rot, ee_pos, kp_goal, joint_origins, valid, ones)
    policy = _actor_dr(env, dr, fields, pen_pos, pen_quat, geom, stack)
    return {"policy": policy, "critic": stack(env.cfg.obs.state_list)}


# ------------------------------------------------------------------ sensing randomisation (cfg.dr, SimToolReal's)


def _delayed(queue: torch.Tensor, values: torch.Tensor, flush: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Push ``values`` into the (N, L, D) queue (newest first; envs in ``flush`` refilled with it first) and return
    the queue and one entry per env picked uniformly: a delay of 0 .. L - 1 steps."""
    if flush.any():
        queue[flush] = values[flush].unsqueeze(1).expand(-1, queue.shape[1], -1)
    queue = torch.roll(queue, shifts=1, dims=1)
    queue[:, 0] = values
    n = values.shape[0]
    idx = torch.randint(0, queue.shape[1], (n,), device=values.device)
    return queue, queue[torch.arange(n, device=values.device), idx]


def _queue(env, name: str, length: int, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The env's queue ``name`` (made, filled with ``values``, at the first call) and the envs to refill: those reset
    in this step (DirectRLEnv.step resets before it observes)."""
    q = getattr(env, name, None)
    if q is None or q.shape[1] != length or q.shape[2] != values.shape[1]:
        q = values.unsqueeze(1).repeat(1, length, 1)
        setattr(env, name, q)
    return q, env.reset_buf.bool()


def _rotation_noise(q_wxyz: torch.Tensor, max_deg: float) -> torch.Tensor:
    """q rotated by an angle uniform in +-max_deg about a uniformly random axis (SimToolReal's sample_delta_quat)."""
    n = q_wxyz.shape[0]
    axis = torch.nn.functional.normalize(torch.randn(n, 3, device=q_wxyz.device), dim=-1)
    angle = torch.empty(n, device=q_wxyz.device).uniform_(-max_deg, max_deg) * (math.pi / 180.0)
    return quat_mul(quat_from_angle_axis(angle, axis), q_wxyz)


def _actor_dr(env, dr, fields: dict, pen_pos, pen_quat, geom, stack) -> torch.Tensor:
    """The actor's observation under cfg.dr: pen fields from the observed (delayed, noisy) pen pose, noisy joint
    velocities, then the whole vector delayed."""
    palm_rot, ee_pos, kp_goal, joint_origins, valid, ones = geom
    pol = dict(fields)
    if dr.use_object_pose_delay_noise:
        vel = torch.cat([env.pen.data.root_lin_vel_w, env.pen.data.root_ang_vel_w], dim=-1)
        state = torch.cat([pen_pos, pen_quat, vel], dim=-1)
        q, flush = _queue(env, "_dr_pen_queue", int(dr.object_pose_delay_max), state)
        env._dr_pen_queue, seen = _delayed(q, state, flush)
        pos = seen[:, 0:3] + torch.randn_like(seen[:, 0:3]) * dr.object_pose_xyz_noise_std
        quat = _rotation_noise(seen[:, 3:7], dr.object_pose_rotation_noise_deg)
        kp = keypoints(pos, quat, env.pen_offsets)
        pol.update({
            "keypoints_rel_ee": rotate_into(palm_rot, kp - ee_pos.unsqueeze(1)),
            "keypoints_rel_goal": kp - kp_goal,
            "keypoints_rel_palm": kp - ee_pos.unsqueeze(1),
            "object_rot": convert_quat(quat, to="xyzw"),
            "object_vel": seen[:, 7:13],
            "object_keypoints_rel_joint": object_keypoints_rel_joint(kp, joint_origins, palm_rot, ones, valid),
            "pen_pose": torch.cat([pos, convert_quat(quat, to="xyzw")], dim=-1),
        })
    if dr.joint_vel_noise_std > 0 or dr.wrist_vel_noise_std > 0:
        n_wrist = len(env.wrist_ids)                     # canonical order: the wrist's joints, then the hand's
        std = torch.full((pol["joint_vel"].shape[1],), float(dr.joint_vel_noise_std), device=env.device)
        std[:n_wrist] = float(dr.wrist_vel_noise_std)
        for f in ("joint_vel", "prev_joint_vel"):
            pol[f] = pol[f] + torch.randn_like(pol[f]) * std
    policy = stack(env.cfg.obs.obs_list, pol)
    if dr.use_obs_delay:
        q, flush = _queue(env, "_dr_obs_queue", int(dr.obs_delay_max), policy)
        env._dr_obs_queue, policy = _delayed(q, policy, flush)
    return policy
