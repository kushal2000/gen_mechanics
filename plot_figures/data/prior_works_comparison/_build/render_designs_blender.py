"""Fig. 4 qualitative panel, Blender version (4 Dec 2026): photoreal renders of each method's top-5 designs
(plot_figures/data/prior_works_comparison/designs/index.csv, category top5_overall) with ONE camera and ONE scale for
every hand. The look is render_hands.py's "product" look ("look A": transparent studio, contact shadow, joint-kind colours).

render_hands.py auto-frames every hand on its own, so its scales differ. This script copies its render_one, imported
read-only, and changes the framing:
  pass 1: frame each hand as render_hands does, and record its camera target and distance;
  pass 2: render every hand at its own target but at the LARGEST distance, with one lens, elevation and azimuth.
Equal distance and lens put every hand at the same scale at its centre. Light scale is common too.

    experiments/04dec_hand_renders/.venv_bpy/bin/python plot_figures/data/prior_works_comparison/_build/render_designs_blender.py \
        [--res 900] [--samples 128]
Output: plot_figures/04_priorWorksComparison/prior_works/renders/<method>_<rank>.png (RGBA) + renders/framing.json.
Local GPU, one process; run while no other Blender render is using the GPU.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(R / "plot_figures/_tools"))
import blender_look as bl      # noqa: E402  (read-only)
import render_hands as rh      # noqa: E402  (read-only: hand_world_pose, LOOKS)

DATA = R / "plot_figures/data/prior_works_comparison/designs"
OUT = R / "plot_figures/04_priorWorksComparison/prior_works/renders"
ap = argparse.ArgumentParser()
ap.add_argument("--res", type=int, default=900); ap.add_argument("--samples", type=int, default=128)
ap.add_argument("--curl", type=float, default=0.3); ap.add_argument("--elev", type=float, default=50)
ap.add_argument("--azim", type=float, default=-35); ap.add_argument("--lens", type=float, default=70)
ap.add_argument("--margin", type=float, default=0.05)
a = ap.parse_args()
LOOK = rh.LOOKS["product"]

rows = [r for r in csv.DictReader(open(DATA / "index.csv")) if r["category"] == "top5_overall"]


def scene_for(urdf, preset, light_scale=None):
    kin = bl.Hand(str(urdf)); q = kin.pose("curl", a.curl); B = rh.hand_world_pose(kin)
    W, _ = kin.fk(q, B); P = kin.vis_points(W, list(kin.links))
    zmin = float(P[:, 2].min()); ctr = (P.min(0) + P.max(0)) / 2; size = float(np.linalg.norm(P.max(0) - P.min(0)))
    bl.setup_scene(preset=preset, resolution=(a.res, a.res), table_z=zmin - 0.0004,
                   light_scale=light_scale if light_scale else max(size, 0.08) / 0.25, light_target=ctr,
                   samples=a.samples if preset == "still" else None, **LOOK)
    rob = bl.add_urdf(str(urdf), colours="jointkind", q=q, base_pose=B)
    return rob, size


# pass 1: per-hand framing (no render)
frames = {}
for r in rows:
    urdf = DATA / r["urdf"]
    rob, size = scene_for(urdf, "preview")
    t, d = bl.frame_points(bl.robot_points(rob), a.elev, a.azim, lens=a.lens, margin=a.margin, fit="circle")
    frames[r["folder"]] = dict(target=[float(x) for x in t], distance=float(d), size=size)
    print(f"[frame] {r['method']} {r['rank']} {r['id']}: d = {d:.3f} m, size = {size * 1000:.0f} mm", flush=True)
D = max(f["distance"] for f in frames.values()); LS = max(max(f["size"] for f in frames.values()), 0.08) / 0.25
print(f"[frame] common distance {D:.3f} m (lens {a.lens} mm), light scale {LS:.2f}", flush=True)

# pass 2: render at the common distance
OUT.mkdir(parents=True, exist_ok=True)
for r in rows:
    urdf = DATA / r["urdf"]; f = frames[r["folder"]]
    scene_for(urdf, "still", light_scale=LS)
    bl.orbit_camera(f["target"], D, a.elev, a.azim, a.lens)
    dst = OUT / f"{r['method']}_{int(r['rank']):02d}.png"; bl.render(str(dst))
    f.update(png=dst.name, method=r["method"], rank=int(r["rank"]), id=r["id"])
    print(f"[render] {dst.name}", flush=True)
json.dump(dict(common_distance_m=D, lens_mm=a.lens, elev=a.elev, azim=a.azim, curl=a.curl, res=a.res, samples=a.samples,
               look="product (render_hands.LOOKS)", colours="jointkind", hands=frames), open(OUT / "framing.json", "w"), indent=1)
print("->", OUT)
