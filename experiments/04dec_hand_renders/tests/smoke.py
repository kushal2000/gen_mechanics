"""Smoke test of blender_look: a grammar hand and a vendor hand on the T-slot table, fast + still presets."""
import sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R / "plot_figures/_tools"))
import numpy as np, blender_look as bl
out = Path(sys.argv[1]); preset = sys.argv[2] if len(sys.argv) > 2 else "fast"
for name, urdf, col in [("grammar", R / "plot_figures/03_diversity/v15_frontier_gen25/urdfs/g0025r05_042580/g0025r05_042580.urdf", "jointkind"),
                        ("wuji", R / "assets/urdf/unified_dynamics_commercial_hands/wuji2/wuji2_left_canoncmount.urdf", "vendor"),
                        ("allegro", R / "assets/urdf/unified_dynamics_commercial_hands/allegro/allegro_left_canoncmount.urdf", "vendor")]:
    t0 = time.time()
    bl.setup_scene(preset=preset, resolution=tuple(int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "1280x720").split("x")), table="tslot", light_target=(0, 0, 0.1))
    kin = bl.Hand(urdf); up, fw = kin.palm_frame()
    Rw = np.eye(4); Rw[:3, :3] = np.stack([np.cross(-up, fw), fw, -up]); Rw[:3, 3] = [0, 0, 0.16]   # palm down, above table
    rob = bl.add_urdf(urdf, colours=col, q=kin.pose("curl", 0.3), base_pose=Rw)
    pen = bl.add_pen(pose=bl.pose_matrix([0.0, 0.0, 0.0056], [1, 0, 0, 0]))
    goal = bl.add_goal_marker(pose=bl.pose_matrix([0.05, 0.08, 0.2], [0.92, 0.0, 0.38, 0.0]))
    bl.orbit_camera((0, 0, 0.09), 0.55, 20, -35, lens=55, fstop=2.8)
    t1 = time.time(); bl.render(out / f"{name}_{preset}.png"); t2 = time.time()
    bl.render(out / f"{name}_{preset}_2.png"); t3 = time.time()
    print(f"{name}: build {t1-t0:.1f}s, render {t2-t1:.1f}s, 2nd render {t3-t2:.1f}s", flush=True)
