"""Promoted 17 Dec 2026 from experiments/28nov_all_fingers/allfingers_env.py (unchanged apart from imports) for the general co-evolution driver, coevolution/coevolve/.

All-fingers gate for the in-hand olympics env (28 Nov 2026; the user's rule: "if you have X fingertips you must use
all of them, otherwise no reward"). A subclass, registered by train_allfingers.py as GenMech-InHandOlympics-AllFingers-v0,
so isaacsimenvs/inhand_olympics/env.py and every running job are untouched.

Every step, each real finger's distance to the pen's SURFACE (the pen as a segment along its long axis minus half its
diameter): the WHOLE finger, the polyline joint -> joint -> fingertip pad, minus LINK_HALF for the links' width (28 Nov:
a fingertip-only test misses grips with the finger's side). Each finger's timer counts the steps since it was last
within ALLF_DIST; gate = every real finger within ALLF_DIST at some point in the last ALLF_WINDOW seconds (a human hand
gaits and regrips, so not all at once). Timers start expired at every reset. With the gate off:
  * no goal counts (each task's success test is ANDed with the gate);
  * no keypoint progress is paid and the best-so-far goal distance is not updated (the distance the reward sees is held
    at max(current, best so far)), so progress made with fingers missing is earned only once they are all in.
The fingertip approach reward, penalties and terminations are unchanged. ALLF_ON=0 makes the class behave exactly as the
base env; ALLF_GUIDE > 0 adds ALLF_GUIDE * mean over real fingertips of max(0, 1 - distance / ALLF_DIST) every step
(reward term "finger_guide"). Settings come from the environment (the trial launcher sets them).
"""
from __future__ import annotations

import os

import torch
from isaaclab.utils.math import quat_apply

from isaacsimenvs.inhand_olympics.env import InHandOlympicsEnv


LINK_HALF = 0.01                                  # m: half the grammar's 20 mm link width


class AllFingersOlympicsEnv(InHandOlympicsEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.allf_on = os.environ.get("ALLF_ON", "1") == "1"
        self.allf_dist = float(os.environ.get("ALLF_DIST", "0.04"))
        self.allf_guide = float(os.environ.get("ALLF_GUIDE", "0"))
        self.allf_window = int(round(float(os.environ.get("ALLF_WINDOW", "1.0")) / float(self.step_dt)))
        from isaacsimenvs.common.robots.finger_layout import finger_layout
        from isaacsimenvs.common.robots.multi_hand import slot_link
        hs = self.hand_set
        self._link_ids = self.robot.find_bodies([slot_link(k) for k in range(hs.n_joints)], preserve_order=True)[0]
        ch = torch.full((len(hs.specs), hs.n_tips, 6), -1, dtype=torch.long)
        for h, sp in enumerate(hs.specs):
            for fi, joints in enumerate(finger_layout(sp).fingers):
                for jj, jn in enumerate(joints[:6]):
                    ch[h, hs.finger_slots[h][fi], jj] = hs.joint_slots[h][jn]
        self._chain = ch.to(self.device)[self.hand_of_env.long()]                      # (N, F, 6) joint slots
        self.since_near = torch.full_like(self.tip_valid, 1e6)
        self.all_fingers = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.tip_surface_dist = torch.zeros_like(self.tip_valid)
        print(f"[allfingers] gate {'on' if self.allf_on else 'off'}, whole finger within {self.allf_dist * 100:.1f} cm "
              f"in the last {self.allf_window} steps, guide {self.allf_guide}",
              flush=True)
        for task in self.tasks:                          # AND every task's success test with the gate
            orig = getattr(task, "gate", None)
            task.gate = (lambda near, _o=orig: (_o(near) if _o else near) & self.all_fingers)

    def _tip_surface_distance(self) -> torch.Tensor:
        pos, quat = self.pen_pose()
        tips = self.fingertips()
        axis = quat_apply(quat, torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(self.num_envs, 3))
        rel = tips - pos.unsqueeze(1)
        t = (rel * axis.unsqueeze(1)).sum(-1).clamp(-self.cfg.pen.length / 2, self.cfg.pen.length / 2)
        tip_d = ((rel - t.unsqueeze(-1) * axis.unsqueeze(1)).norm(dim=-1) - self.cfg.pen.diameter / 2).clamp(min=0.0)
        n = self.num_envs
        P = self.robot.data.body_pos_w[:, self._link_ids] - self.scene.env_origins.unsqueeze(1)       # (N, J, 3)
        ch = self._chain
        pts = torch.where((ch >= 0).unsqueeze(-1), P[torch.arange(n, device=self.device)[:, None, None], ch.clamp(min=0)],
                          tips.unsqueeze(2).expand(-1, -1, ch.shape[2], -1))
        poly = torch.cat([pts, tips.unsqueeze(2)], dim=2)                                              # (N, F, 7, 3)
        u = torch.linspace(0, 1, 6, device=self.device)
        seg = (poly[:, :, :-1, None, :] * (1 - u)[:, None] + poly[:, :, 1:, None, :] * u[:, None]).reshape(n, poly.shape[1], -1, 3)
        r2 = seg - pos[:, None, None, :]
        t2 = (r2 * axis[:, None, None, :]).sum(-1).clamp(-self.cfg.pen.length / 2, self.cfg.pen.length / 2)
        whole = ((r2 - t2.unsqueeze(-1) * axis[:, None, None, :]).norm(dim=-1) - self.cfg.pen.diameter / 2 - LINK_HALF)
        return torch.minimum(whole.clamp(min=0.0).amin(-1), tip_d)

    def _goal_distance(self) -> torch.Tensor:
        d = super()._goal_distance()
        self.tip_surface_dist = self._tip_surface_distance()
        valid = self.tip_valid > 0
        near = self.tip_surface_dist <= self.allf_dist
        self.since_near = torch.where(near, torch.zeros_like(self.since_near), self.since_near + 1)
        close = (self.since_near <= self.allf_window) | ~valid
        self.all_fingers = close.all(dim=1) if self.allf_on else torch.ones_like(self.all_fingers)
        if not self.allf_on:
            return d
        held = torch.where(torch.isnan(self.closest_goal_dist), d, torch.maximum(d, self.closest_goal_dist))
        return torch.where(self.all_fingers, d, held)

    def _reset_idx(self, env_ids) -> None:
        super()._reset_idx(env_ids)
        if hasattr(self, "since_near"):
            ids = torch.as_tensor(env_ids if env_ids is not None else self.robot._ALL_INDICES, device=self.device, dtype=torch.long)
            self.since_near[ids] = 1e6

    def _get_rewards(self) -> torch.Tensor:
        reward = super()._get_rewards()
        valid = self.tip_valid
        frac = (self.tip_surface_dist <= self.allf_dist).float() * valid
        self.extras["log"]["allfingers/gate_share"] = self.all_fingers.float().mean()
        self.extras["log"]["allfingers/finger_share_near"] = (frac.sum(1) / valid.sum(1)).mean()
        if self.allf_guide > 0:
            prox = ((1.0 - self.tip_surface_dist / self.allf_dist).clamp(min=0.0) * valid).sum(1) / valid.sum(1)
            guide = self.allf_guide * prox
            self.reward_terms["finger_guide"] = guide
            self.extras["log"]["reward/finger_guide"] = guide.mean()
            reward = reward + guide
        return reward
