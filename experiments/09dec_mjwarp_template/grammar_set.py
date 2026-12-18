"""The 27 Oct random grammar hands as TemplateRobots on their set's grid (the multi:template: scene's tree)."""
from __future__ import annotations

import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GRAMMAR = REPO / "assets/urdf/27oct_grammar_random_hands"
# WristCfg's defaults (inhand_olympics/env_cfg.py), without importing the Isaac Lab config module
WRIST = types.SimpleNamespace(x_range=(-0.10, 0.10), y_range=(-0.10, 0.10), z_range=(0.02, 0.20),
                              roll_range=(-1.5708, 0.3491), pitch_range=(-1.2217, 1.3963), yaw_range=(-0.3491, 0.5236),
                              prismatic_effort_limit=100.0, prismatic_velocity_limit=1.0, revolute_effort_limit=20.0,
                              revolute_velocity_limit=6.0, link_mass=0.01)


def grammar_set(limit: int | None = None):
    """(names, TemplateRobots, SlotGrid) for the grammar hands, sorted by name, on the grid of ALL of them."""
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout, grid_for
    from isaacsimenvs.common.robots.template_robot import template_robot
    from isaacsimenvs.inhand_olympics.wrist import palm_down_rotation, palm_frame
    dirs = sorted(p for p in GRAMMAR.iterdir() if p.is_dir())
    specs = [get_robot_spec(str(d / f"{d.name}.spec.json")) for d in dirs]
    lays = [finger_layout(s) for s in specs]
    grid = grid_for(lays)
    keep = range(len(dirs)) if limit is None else range(min(limit, len(dirs)))
    robots = [template_robot(specs[i], lays[i].with_grid(grid), WRIST, palm_down_rotation(palm_frame(specs[i])))
              for i in keep]
    return [dirs[i].name for i in keep], robots, grid

