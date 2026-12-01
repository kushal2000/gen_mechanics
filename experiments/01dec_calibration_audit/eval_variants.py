"""Calibration audit evals (1 Dec 2026): experiments/30nov_evals/zero_shot_multi.py (one Isaac scene, 100 envs per hand,
sampled actions, same metrics) with observation-level PATCHES applied to chosen hands after the env is built, so a hand
and its patched copy are scored in the same run. A patched copy is a separate spec file (same URDF) so the scene holds
two articulations. Patches (--patch <hand index>:<kind>[=<arg>], repeatable):
  extents=n,w,l     the palm_extents observation set to these metres (e.g. the grammar's 20 mm thickness)
  thick=n           only the thickness (grasp-normal) entry set
  tipext=mm         each finger's last joint_link_vec lengthened by mm along itself (fingertip point -> the mesh's tip end)
With CLAMP_STATS=<json path> in the environment, every step's raw finger targets (before the real-limit clamp) and joint
positions are compared with each joint's real limits; per hand and joint slot the share of env-steps whose target is past
the upper / lower limit and whose position sits within 1 deg of it is written to that file every 100 steps.
Physical variants (new URDF / spec) are separate spec files built by make_variants.py.
    .venv_isaacsim/bin/python experiments/01dec_calibration_audit/eval_variants.py --hands <refs> --patch 1:thick=0.02 \
        --policies v14/k5_allf:12 --results <json>
"""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/30nov_evals"), str(REPO / "experiments/14nov_analyze_v4")]

PATCHES: dict[int, list[tuple[str, str]]] = {}
argv = []
it = iter(sys.argv[1:])
for a in it:
    if a == "--patch":
        idx, rest = next(it).split(":", 1)
        k, _, v = rest.partition("=")
        PATCHES.setdefault(int(idx), []).append((k, v))
    else:
        argv.append(a)
sys.argv = [sys.argv[0]] + argv


def _patched_cls():
    import torch
    from isaacsimenvs.inhand_olympics import env as envmod
    Base = envmod.InHandOlympicsEnv

    class Patched(Base):
        def __init__(self, cfg, *a, **k):
            super().__init__(cfg, *a, **k)
            hand_of = self.hand_of_env.long()
            for hi, plist in PATCHES.items():
                m = hand_of == hi
                for kind, arg in plist:
                    if kind == "extents":
                        self.palm_extents[m] = torch.tensor([float(x) for x in arg.split(",")], device=self.device)
                    elif kind == "thick":
                        self.palm_extents[m, 0] = float(arg)
                    elif kind == "tipext":
                        hs = self.hand_set; spec = hs.specs[hi]
                        from isaacsimenvs.common.robots.finger_layout import finger_layout
                        slots = list(hs.joint_slots[hi])
                        for js in finger_layout(spec).fingers:
                            s = slots[js[-1]]
                            v = self._joint_link_vec_local[m, s]
                            self._joint_link_vec_local[m, s] = v * (1 + float(arg) / 1000 / v.norm(dim=-1, keepdim=True))
                    else:
                        raise ValueError(kind)
                    print(f"[eval-variants] hand {hi}: {kind}={arg} on {int(m.sum())} envs", flush=True)
            self._clamp_out = os.environ.get("CLAMP_STATS")
            if self._clamp_out:
                z = lambda: torch.zeros_like(self.joint_lower)            # noqa: E731
                self._cs = {"t_hi": z(), "t_lo": z(), "q_hi": z(), "q_lo": z()}; self._cs_steps = 0

        def action_to_target(self, actions):
            out = super().action_to_target(actions)
            if getattr(self, "_clamp_out", None):
                from isaacsimenvs.inhand_olympics import action_map
                raw = action_map.action_to_target(actions, self.act_lower, self.act_upper, self.joint_home,
                                                  self.cfg.action.finger_target)
                lo, hi, q, tol = self.joint_lower, self.joint_upper, self.robot.data.joint_pos, math.radians(1.0)
                on = (hi - lo) > 1e-6
                self._cs["t_hi"] += ((raw > hi + 1e-4) & on).float(); self._cs["t_lo"] += ((raw < lo - 1e-4) & on).float()
                self._cs["q_hi"] += ((q > hi - tol) & on).float(); self._cs["q_lo"] += ((q < lo + tol) & on).float()
                self._cs_steps += 1
                if self._cs_steps % 100 == 0:
                    self._dump_clamp()
            return out

        def _dump_clamp(self):
            hs, hand_of = self.hand_set, self.hand_of_env.long()
            perm = self.perm_lab_to_canon.tolist() if hasattr(self.perm_lab_to_canon, "tolist") else list(self.perm_lab_to_canon)
            res = {"steps": self._cs_steps}
            for hi_, spec in enumerate(hs.specs):
                m = hand_of == hi_
                if not bool(m.any()):
                    continue
                off = len(self.wrist_ids)                     # canonical order: the wrist joints first, then the hand slots
                slot_name = {off + sl: spec.hand_joint_names[k] for k, sl in enumerate(hs.joint_slots[hi_])}
                rows = {}
                for canon, lab in enumerate(perm):
                    if canon not in slot_name:
                        continue
                    lo_deg = math.degrees(float(self.joint_lower[m][0, lab])); hi_deg = math.degrees(float(self.joint_upper[m][0, lab]))
                    rows[slot_name[canon]] = {"slot": canon, "limits_deg": [round(lo_deg, 1), round(hi_deg, 1)],
                                              **{k: round(float(v[m][:, lab].mean()) / self._cs_steps, 4) for k, v in self._cs.items()}}
                res[spec.name] = rows
            Path(self._clamp_out).write_text(json.dumps(res, indent=1))
    return Patched


if __name__ == "__main__":
    import zero_shot_multi as zm
    real_run = zm.run

    def run(args):
        from isaacsimenvs.inhand_olympics import env as envmod
        envmod.InHandOlympicsEnv = _patched_cls()
        return real_run(args)
    zm.run = run
    zm.main()
