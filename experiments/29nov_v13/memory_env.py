"""Memory for the in-hand olympics policy (29 Nov 2026, v13 = v12 + memory; the user's pick). v12's policy uses every finger
on its own hands but rarely lifts the pen on hands it has not seen; a short history lets it work out, within the episode,
how an unfamiliar hand responds to its commands (DexFormer 2.0: -27 points on held-out embodiments without memory).

Three observation fields, H = 8 past samples at steps t-16, t-14, .. t-2 (S = 2; the last ~0.27 s at 60 Hz), oldest first:
  joint_pos_hist        per hand joint, its normalised angle         -> a token field (stride H)
  action_target_hist    per hand joint, its commanded target         -> a token field (stride H)
  keypoints_rel_ee_hist the pen's 4 keypoints in the palm frame (12) -> global context (12 H)
They are appended at the END of obs_list / state_list. Nothing shared is edited: importing this module patches, in this
process only, the env's field sizes and observation builder (isaacsimenvs.inhand_olympics.env) and the token layout the
joint transformer reads (isaacsimenvs.common.obs_layout). History is cleared to the current sample at every episode reset
(not at a goal hit, which also zeroes episode_length_buf).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "28nov_all_fingers"))

import isaacsimenvs.common.obs_layout as _layout          # noqa: E402
import isaacsimenvs.inhand_olympics.env as _envmod         # noqa: E402
from allfingers_env import AllFingersOlympicsEnv           # noqa: E402

H, S = 8, 2
KP = 12                                                    # 4 keypoints x 3
HIST_FIELDS = ("joint_pos_hist", "action_target_hist", "keypoints_rel_ee_hist")


def _hist_sizes(n_hand: int) -> dict[str, int]:
    return {"joint_pos_hist": H * n_hand, "action_target_hist": H * n_hand, "keypoints_rel_ee_hist": KP * H}


# --- the network's token layout (obs_layout looks these globals up at call time) -------------------------------------
if "joint_pos_hist" not in _layout.HAND_TOKEN_FIELDS:
    _orig_obs_field_sizes = _layout.obs_field_sizes

    def _obs_field_sizes(spec, extra_sizes=None):
        return {**_orig_obs_field_sizes(spec, extra_sizes), **_hist_sizes(spec.num_hand_joints)}

    _layout.obs_field_sizes = _obs_field_sizes
    _layout.HAND_TOKEN_FIELDS["joint_pos_hist"] = H
    _layout.HAND_TOKEN_FIELDS["action_target_hist"] = H
    _layout.OPTIONAL_HAND_TOKEN_FIELDS = _layout.OPTIONAL_HAND_TOKEN_FIELDS | {"joint_pos_hist", "action_target_hist"}

# --- the env's field sizes (env.py calls field_sizes through its module namespace) ----------------------------------
_orig_field_sizes = _envmod.field_sizes


def _field_sizes(n_joints, n_hand, n_tips, n_tasks):
    return {**_orig_field_sizes(n_joints, n_hand, n_tips, n_tasks), **_hist_sizes(n_hand)}


_envmod.field_sizes = _field_sizes
_orig_build = _envmod.build_observations


class MemoryAllFingersEnv(AllFingersOlympicsEnv):
    def _hist_layout(self, names):
        """Offsets of the current-step fields the history is built from, in a list without the history fields."""
        from isaacsimenvs.inhand_olympics.tasks import NUM_TASK_SLOTS
        n_hand = self.joint_enabled.shape[1]
        n_joints = self.cfg.action_space
        sizes = _orig_field_sizes(n_joints, n_hand, self.tip_valid.shape[1], NUM_TASK_SLOTS)   # as env.py sizes them
        off, cur = {}, 0
        for f in names:
            off[f] = (cur, cur + sizes[f])
            cur += sizes[f]
        return off, n_joints - n_hand

    def _reset_idx(self, env_ids) -> None:
        super()._reset_idx(env_ids)
        if not hasattr(self, "_mem_fresh"):
            self._mem_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        ids = torch.as_tensor(env_ids if env_ids is not None else self.robot._ALL_INDICES, device=self.device, dtype=torch.long)
        self._mem_fresh[ids] = True

    def _get_observations(self) -> dict:
        o = self.cfg.obs
        full = {"policy": list(o.obs_list), "critic": list(o.state_list)}
        base = {k: [f for f in v if f not in HIST_FIELDS] for k, v in full.items()}
        for k, v in full.items():                              # history fields must close the list
            tail = v[len(base[k]):]
            if base[k] + tail != v:
                raise ValueError(f"{k} list: put {HIST_FIELDS} at the end, got {v}")
        o.obs_list, o.state_list = tuple(base["policy"]), tuple(base["critic"])
        try:
            out = _orig_build(self)
        finally:
            o.obs_list, o.state_list = tuple(full["policy"]), tuple(full["critic"])
        off, n_arm = self._hist_layout(base["policy"])
        pol = out["policy"]
        jp = pol[:, off["joint_pos"][0]:off["joint_pos"][1]][:, n_arm:]
        tg = pol[:, off["prev_action_targets"][0]:off["prev_action_targets"][1]][:, n_arm:]
        kp = pol[:, off["keypoints_rel_ee"][0]:off["keypoints_rel_ee"][1]]
        cur = torch.cat([jp, tg, kp], dim=1)                     # (N, 2 n_hand + 12)
        n_hand = jp.shape[1]
        if not hasattr(self, "_mem_buf") or self._mem_buf.shape[-1] != cur.shape[1]:
            self._mem_buf = cur.unsqueeze(1).repeat(1, H * S, 1)  # (N, H S, D), oldest first
            self._mem_fresh = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        fresh = self._mem_fresh
        if bool(fresh.any()):
            self._mem_buf[fresh] = cur[fresh].unsqueeze(1).expand(-1, H * S, -1)
            self._mem_fresh = torch.zeros_like(fresh)
        hist = self._mem_buf[:, ::S]                             # (N, H, D): steps t-HS .. t-S, every S-th, oldest first
                                                                 # (t-1 is already in the obs as prev_joint_pos)
        fields = {
            "joint_pos_hist": hist[:, :, :n_hand].transpose(1, 2).reshape(self.num_envs, -1),          # joint-major
            "action_target_hist": hist[:, :, n_hand:2 * n_hand].transpose(1, 2).reshape(self.num_envs, -1),
            "keypoints_rel_ee_hist": hist[:, :, 2 * n_hand:].reshape(self.num_envs, -1),
        }
        clamp = o.clamp_abs_observations
        for k, key in (("policy", "policy"), ("critic", "critic")):
            extra = [fields[f] for f in full[k] if f in HIST_FIELDS]
            if extra:
                out[key] = torch.cat([out[key], torch.cat(extra, dim=1).clamp(-clamp, clamp)], dim=1)
        self._mem_buf = torch.cat([self._mem_buf[:, 1:], cur.unsqueeze(1)], dim=1)   # this step joins the past
        return out


_envmod.build_observations = _orig_build                  # the base env is unchanged; only this class appends history
