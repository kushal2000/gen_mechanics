"""Static palm-up renders with colours='paper' (curl 0.3, camera 50 deg up) of frontier corners, to compare with the
Fig. 1 insets drawn for the paper. Writes experiments/04dec_zero_shot_videos/tests/paper_inset_cmp/<id>.png.
    experiments/04dec_hand_renders/.venv_bpy/bin/python experiments/04dec_frontier_videos/inset_cmp.py <id> ..."""
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "plot_figures/_tools")); import blender_look as bl  # noqa: E402
OUT = REPO / "experiments/04dec_zero_shot_videos/tests/paper_inset_cmp"
for hid in sys.argv[1:]:
    urdf = REPO / f"plot_figures/01_splash/pareto_frontier_insets/urdfs/{hid}/{hid}.urdf"
    bl.setup_scene(preset="fast", resolution=(800, 800), table="matte", table_z=0.0, light_target=(0, 0, 0.05), look="AgX - Punchy")
    kin = bl.Hand(urdf); up, fw = kin.palm_frame()
    Rw = np.eye(4); Rw[:3, :3] = np.linalg.inv(np.stack([np.cross(up, fw), fw, up])); Rw[:3, 3] = [0, 0, 0.12]
    rob = bl.add_urdf(urdf, colours="paper", base_pose=Rw, q=kin.pose("curl", 0.3))
    bl.frame_points(bl.robot_points(rob), 50, -30, lens=60, margin=0.08, fit="square")
    print(bl.render(OUT / f"{hid}.png"))
