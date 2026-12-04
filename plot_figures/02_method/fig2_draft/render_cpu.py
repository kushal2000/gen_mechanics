"""CPU-only Blender stills for the Fig. 2 draft (4 Dec 2026): render_hands.py's 'product' look (transparent background,
jointkind colours: flexion blue / abduction red / roll green) via plot_figures/_tools/blender_look.py, but forced onto
the CPU (OpenImageDenoise, fixed thread count) so it runs without a GPU allocation.

    experiments/04dec_hand_renders/.venv_bpy/bin/python plot_figures/02_method/fig2_draft/render_cpu.py LIST.txt OUT_DIR
LIST.txt: one URDF path per line (repo-relative or absolute). Output: OUT_DIR/<urdf stem>.png (skips existing)."""
import os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
R = next(p for p in HERE.parents if (p / ".git").exists())
sys.path.insert(0, str(R / "plot_figures/_tools"))
import blender_look as bl                       # noqa: E402
from render_hands import LOOKS, hand_world_pose  # noqa: E402

RES, CURL, ELEV, AZIM, THREADS = int(os.environ.get("RES", 640)), 0.3, 50, -35, int(os.environ.get("THREADS", 8))


def render(urdf, dst):
    import bpy
    kin = bl.Hand(str(urdf)); q = kin.pose("curl", CURL); B = hand_world_pose(kin)
    W, _ = kin.fk(q, B); P = kin.vis_points(W, list(kin.links))
    zmin = float(P[:, 2].min()); ctr = (P.min(0) + P.max(0)) / 2; size = float(np.linalg.norm(P.max(0) - P.min(0)))
    bl.setup_scene(preset="fast", resolution=(RES, RES), table_z=zmin - 0.0004, light_scale=max(size, 0.08) / 0.25,
                   light_target=ctr, device="CPU", **LOOKS["product"])
    sc = bpy.context.scene
    sc.cycles.denoiser = "OPENIMAGEDENOISE"; sc.render.threads_mode = "FIXED"; sc.render.threads = THREADS
    rob = bl.add_urdf(str(urdf), colours="jointkind", q=q, base_pose=B)
    bl.frame_points(bl.robot_points(rob), ELEV, AZIM, lens=70, margin=0.05, fit="circle")
    bl.render(str(dst))


if __name__ == "__main__":
    os.nice(10)
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    for line in open(sys.argv[1]):
        u = Path(line.strip())
        if not line.strip():
            continue
        u = u if u.is_absolute() else R / u
        dst = out / f"{u.stem}.png"
        if dst.exists():
            continue
        t = time.time(); render(u, dst); print(f"{u.stem}: {time.time() - t:.1f}s", flush=True)
