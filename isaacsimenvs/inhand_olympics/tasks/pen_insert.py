"""Insert the pen into a matched square slot (env_cfg.PenInsertCfg; 17 Dec 2026), modelled on Play2Perfect's
tight_insertion (isaacsimenvs/tasks/precise_assembly, goal_mode preInsertAndFinal, no retract).

The socket (scene.py, built only when "pen_insert" is in task.names) is one kinematic body: a plate ``plate`` thick and
four walls around a square hole, the box pen's section + ``clearance`` per side (0.5 mm), ``depth`` deep. At every
reset it moves to a random spot (``socket_x_range`` / ``socket_y_range``, at least ``min_socket_distance`` from the
pen's start) at a yaw in +-``socket_yaw_range_deg``. The pen starts flat near ``centre_xy`` at a random yaw.

Goals, the pen upright with its drawn end down (the keypoints tell the ends apart), its roll the hole's (its section's
sides along the hole's):
  A  pre-insert: the lower end ``pre_insert_gap`` above the rim (Play2Perfect's pre-insert pose: 1 mm above the hole)
  B  inserted: the lower end ``floor_gap`` above the floor
The episode ends at B: the task sets goal.max_successes to the number of goals, so pen_insert runs alone (it refuses to
mix with other tasks). goals/episode 2 = inserted (1 without pre_insert).

The actor's observations are v16's. With pen.keypoints="axis" (v16's) the keypoints lie on the pen's axis, so neither
the pen's roll nor the hole's yaw is observed, and the success test ignores roll; physically the pen only goes in when
its roll matches the hole to about 2 degrees, so the policy has to find the alignment by feel.

The round peg (cfg.peg = "round"; peg_geometry.py, mjfit's construction): a round peg on the pen's tip end, always the
insert end, into a circumscribed-n-gon hole it fits at any roll; the lower end in A / B is the peg's end, and the goal's
roll is the pen's own when the goal is set (roll is free). With "corners" the goal
fixes the roll too: of the four hole-compatible rolls (hole yaw + k quarter turns; the section is square), the one
nearest the pen's orientation when the goal is set (``snap_roll``), so the policy is never asked to turn 90 deg for
nothing.

Success, rewards and terminations are the env's. The first goal needs 1 step (at goal.first_goal_tolerance, or the
tighter ``pre_insert_tolerance`` when set); every later one needs ``hold_steps`` consecutive steps. The task is carried: the floor keeps the inserted pen ``plate`` above the
table, beyond termination.table_touch_margin. No pushes.
"""
from __future__ import annotations

import math

import torch
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul

from ..goals import yaw_quat

A, B = 0, 1


class PenInsert:
    name = "pen_insert"
    carried = True                  # the pen touching the table after the first goal ends the episode
    perturbed = False
    first_goal_steps = 1

    def __init__(self, env):
        self.env = env
        self.cfg = c = env.cfg.pen_insert
        if getattr(env, "socket", None) is None:
            raise ValueError("pen_insert needs the socket (scene.py builds it when 'pen_insert' is in task.names)")
        if len(env.cfg.task.names) != 1:
            raise ValueError("pen_insert cannot be mixed with other tasks: the socket stands in every env")
        p = env.cfg.pen
        if p.shape != "box" or p.twist:
            raise ValueError("pen_insert is built for the one-piece box pen (pen.shape='box')")
        if c.plate <= env.cfg.termination.table_touch_margin:
            raise ValueError("pen_insert.plate must exceed termination.table_touch_margin (an inserted pen would count "
                             "as dropped)")
        self.success_steps = int(c.hold_steps)
        self.half_len = p.length / 2
        # The round peg (cfg.peg = "round"): on the pen's tip (+x) end, always the insert end; the hole as deep as the
        # peg is long. lower_to_centre: from the pen's lower end (the peg's end) to its centre; rim: above the table.
        self.round = c.peg == "round"
        if c.peg not in ("none", "round"):
            raise ValueError(f"pen_insert.peg: none | round, not {c.peg!r}")
        if self.round and c.peg_diameter >= p.diameter:
            raise ValueError("pen_insert.peg_diameter must be under the pen's section")
        self.lower_to_centre = self.half_len + (c.peg_length if self.round else 0.0)
        self.rim = c.plate + (c.peg_length if self.round else c.depth)
        self._peg_points = None
        if self.round:                                 # the peg's end-face corners, for env.pen_lowest_height
            from ..peg_geometry import round_geometry
            g = round_geometry(p.diameter, c.peg_diameter, c.clearance, c.wall, c.peg_max_error)
            ring = torch.as_tensor(g["peg"], dtype=torch.float32, device=env.device)
            self._peg_points = torch.cat([torch.full((len(ring), 1), self.half_len + c.peg_length, device=env.device),
                                          ring], dim=1)
        self.phases = [A, B] if c.pre_insert else [B]
        if env.cfg.goal.max_successes != len(self.phases):
            print(f"[pen_insert] goal.max_successes {env.cfg.goal.max_successes} -> {len(self.phases)} (the episode "
                  f"ends at the insertion)", flush=True)
            env.cfg.goal.max_successes = len(self.phases)
        n, dev = env.num_envs, env.device
        self.down = torch.ones(n, device=dev)                       # +1: the tip (+x end) goes down; -1: the tail
        self.socket_pos = torch.zeros(n, 3, device=dev)             # env frame: the floor's centre, on the table top
        self.socket_yaw = torch.zeros(n, device=dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.placement_ok = torch.ones(n, dtype=torch.bool, device=dev)   # the last draw met both placement rules

    def _round_upright(self, ids: torch.Tensor, near: torch.Tensor | None) -> torch.Tensor:
        """The round peg's goal orientation: the long axis vertical, the peg (tip end) down, its roll FREE -- the turn
        about the vertical closest to ``near`` (the pen's orientation, wxyz), else the hole's yaw. For q = yaw(psi) x
        q_down, |<q, near>| = |<yaw(psi), near x q_down*>| is largest at psi = 2 atan2(z, w) of near x q_down*."""
        n = len(ids)
        q = torch.zeros(n, 4, device=self.env.device)
        q[:, 0], q[:, 2] = math.cos(math.pi / 4), math.sin(math.pi / 4)        # +x -> -z: the tip end down
        if near is None:
            return quat_mul(yaw_quat(self.socket_yaw[ids]), q)
        m = quat_mul(near, quat_conjugate(q))
        return quat_mul(yaw_quat(2 * torch.atan2(m[:, 3], m[:, 0])), q)

    def _upright(self, ids: torch.Tensor, near: torch.Tensor | None = None) -> torch.Tensor:
        """(len(ids), 4) wxyz: the long axis vertical, the drawn end down (a quarter turn about y takes +x to -z), then
        turned about the vertical by the hole's yaw + k quarter turns (the section's sides along the hole's). k: the
        square section fits the hole at all four, so the one nearest ``near`` (the pen's orientation, (len(ids), 4)
        wxyz) when given and cfg.snap_roll; else k = 0. The round peg: _round_upright."""
        if self.round:
            return self._round_upright(ids, near)
        a = self.down[ids] * (math.pi / 4)
        q = torch.zeros(len(ids), 4, device=self.env.device)
        q[:, 0], q[:, 2] = torch.cos(a), torch.sin(a)
        if near is None or not self.cfg.snap_roll:
            return quat_mul(yaw_quat(self.socket_yaw[ids]), q)
        cand = torch.stack([quat_mul(yaw_quat(self.socket_yaw[ids] + k * math.pi / 2), q) for k in range(4)], 1)
        k = (cand * near.unsqueeze(1)).sum(-1).abs().argmax(1)          # the smallest rotation from the pen's pose
        return cand[torch.arange(len(ids), device=self.env.device), k]

    def _goal(self, ids: torch.Tensor, near: torch.Tensor | None = None) -> None:
        c, top = self.cfg, self.env.cfg.table.top_height
        pos = self.socket_pos[ids].clone()
        lower = torch.where(self.phase[ids] == A,
                            torch.full_like(pos[:, 2], top + self.rim + c.pre_insert_gap),
                            torch.full_like(pos[:, 2], top + c.plate + c.floor_gap))
        pos[:, 2] = lower + self.lower_to_centre
        self.env.set_goal(ids, pos, self._upright(ids, near))

    def _finger_points(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(n, P, 3) env-frame points of each env's fingers just after the env's finger reset -- every finger link's frame
        (its joint) and every fingertip pad, as env._table_margin reads them -- and (n, P) which are real."""
        env = self.env
        env.sim.physics_sim_view.update_articulations_kinematic()
        T = (env.robot.slot_link_transforms() if hasattr(env.robot, "slot_link_transforms")
             else env.robot.root_physx_view.get_link_transforms())                  # (N, B, 7) world, quats xyzw
        o = env.scene.env_origins[ids].unsqueeze(1)
        links = T[ids.unsqueeze(1), env.reset_link_idx.unsqueeze(0), :3] - o
        tips = env.tip_body_idx[ids]
        tp, tq = T[ids.unsqueeze(1), tips, :3], T[ids.unsqueeze(1), tips, 3:7]
        tq = torch.cat([tq[..., 3:4], tq[..., :3]], -1)
        pad = tp + quat_apply(tq.reshape(-1, 4), env.tip_offsets[ids].reshape(-1, 3)).view(tp.shape) - o
        valid = torch.cat([env.reset_link_valid[ids], (env.tip_valid[ids] > 0) & (tips != env.palm_body)], 1)
        return torch.cat([links, pad], 1), valid

    def _sample_socket(self, ids: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """(n, 2) socket centres, uniform in the ranges: 32 draws per env, the first at least min_socket_distance from
        the pen's ``start`` (n, 2) AND clear of the hand as reset (no finger point below the rim + 1 cm within the
        socket's outer half-diagonal + 1 cm); failing that, the farthest clear one; failing that, the farthest."""
        c, env, dev, n, k = self.cfg, self.env, self.env.device, start.shape[0], 32
        lo = torch.tensor([c.socket_x_range[0], c.socket_y_range[0]], device=dev)
        hi = torch.tensor([c.socket_x_range[1], c.socket_y_range[1]], device=dev)
        cand = lo + (hi - lo) * torch.rand(n, k, 2, device=dev)
        d = (cand - start.unsqueeze(1)).norm(dim=-1)
        pts, valid = self._finger_points(ids)
        low = valid & (pts[..., 2] - env.cfg.table.top_height < self.rim + 0.01)          # (n, P)
        reach = (env.cfg.pen.diameter / 2 + c.clearance + c.wall) * math.sqrt(2) + 0.01
        near = (cand.unsqueeze(2) - pts[..., :2].unsqueeze(1)).norm(dim=-1) < reach                # (n, k, P)
        clear = ~(near & low.unsqueeze(1)).any(-1)
        ok = (d >= c.min_socket_distance) & clear
        far_clear = torch.where(clear, d, torch.full_like(d, -1.0)).argmax(1)
        idx = torch.where(ok.any(1), ok.float().argmax(1), torch.where(clear.any(1), far_clear, d.argmax(1)))
        self.placement_ok[ids] = ok.any(1)
        return cand[torch.arange(n, device=dev), idx]

    def reset(self, ids: torch.Tensor) -> None:
        env, c, n, dev = self.env, self.cfg, len(ids), self.env.device
        top = env.cfg.table.top_height
        start = torch.tensor(c.centre_xy, device=dev) + (torch.rand(n, 2, device=dev) * 2 - 1) * c.pen_jitter
        sp = torch.cat([self._sample_socket(ids, start), torch.full((n, 1), top, device=dev)], dim=-1)
        self.socket_pos[ids] = sp
        self.socket_yaw[ids] = (torch.rand(n, device=dev) * 2 - 1) * math.radians(c.socket_yaw_range_deg)
        env.socket.write_root_pose_to_sim(torch.cat([sp + env.scene.env_origins[ids], yaw_quat(self.socket_yaw[ids])],
                                                    dim=-1), ids)
        env.socket.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), ids)
        pp = torch.cat([start, torch.full((n, 1), env.pen_rest_height, device=dev)], dim=-1)
        q0 = yaw_quat(env.start_pen_yaw(n))
        env.place_pen(ids, pp, q0)
        if self._peg_points is not None and len(env.pen_extreme_points) == 8:     # once: the box's corners + the peg's
            env.pen_extreme_points = torch.cat([env.pen_extreme_points, self._peg_points], dim=0)
        self.down[ids] = (torch.ones(n, device=dev) if self.round
                          else torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0))
        self.phase[ids] = self.phases[0]
        self._goal(ids, q0)

    def next_goal(self, ids: torch.Tensor) -> None:
        """A -> B (B repeats; the env ends the episode at goal.max_successes)."""
        self.phase[ids] = B
        self._goal(ids, self.env.pen_pose()[1][ids])

    def gate(self, near: torch.Tensor) -> torch.Tensor:
        """Goal A at pre_insert_tolerance (when set): the env's own test (its first-goal tolerance) AND this one."""
        tol = self.cfg.pre_insert_tolerance
        if not tol:
            return near
        return torch.where(self.phase == A, near & (self.env.goal_dist < tol), near)

    def log(self) -> dict:
        """The share of envs in the insert phase, and of envs whose pen is in its hole (lower end below the rim, centre
        within 1 cm of the hole's axis), and how deep (m below the rim) over those."""
        env, c = self.env, self.cfg
        mine = env.task_id == env.tasks.index(self)
        if not bool(mine.any()):
            return {}
        m = mine.float().sum()
        pos, _ = env.pen_pose()
        top = env.cfg.table.top_height
        rim = top + self.rim
        lowest = env.pen_lowest_height() + top
        inside = mine & (lowest < rim) & ((pos[:, :2] - self.socket_pos[:, :2]).norm(dim=-1) < 0.01)
        return {"insert/placement_ok": (self.placement_ok & mine).float().sum() / m,
                "insert/phase_insert": ((self.phase == B) & mine).float().sum() / m,
                "insert/inside_hole": inside.float().sum() / m,
                "insert/depth_below_rim": (torch.where(inside, rim - lowest, torch.zeros_like(lowest)).sum()
                                           / inside.float().sum().clamp(min=1.0))}
