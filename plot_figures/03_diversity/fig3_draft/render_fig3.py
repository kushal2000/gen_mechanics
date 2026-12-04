"""Blender renders for the Fig. 3 draft (4 Dec 2026): every hand in one look (plot_figures/_tools/blender_look.py, the
"product" look of render_hands.py / the splash insets: palm up, flexion joints at 0.3 of their range, fixed 3/4 camera at
50 deg elevation, studio light, contact shadow, transparent PNG) and ONE camera distance and lens for every hand, so all
renders share one scale (render_hands.py instead auto-frames each hand). Commercial hands: vendor visual meshes and
colours; ours: joint-kind colours (flexion blue, abduction red, roll green). CPU only (house rule).

Input: data/render_list.csv (name, urdf, colours), written by plot.py. Output: renders/<name>.png + renders/camera.json.
If the camera distance changes (a bigger hand joins the list), everything is re-rendered.
    experiments/04dec_hand_renders/.venv_bpy/bin/python plot_figures/03_diversity/fig3_draft/render_fig3.py [--res 900] [--samples 64]
"""
from __future__ import annotations

import argparse, csv, json, math, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = next(p for p in HERE.parents if (p / ".git").exists())
sys.path.insert(0, str(R / "plot_figures/_tools"))
import blender_look as bl  # noqa: E402
from render_hands import LOOKS, hand_world_pose  # noqa: E402

ELEV, AZIM, LENS, CURL = 50.0, -35.0, 70.0, 0.3


def prep(urdf):
    kin = bl.Hand(urdf); q = kin.pose("curl", CURL); B = hand_world_pose(kin)
    W, _ = kin.fk(q, B); P = kin.vis_points(W, list(kin.links))
    ctr = (P.min(0) + P.max(0)) / 2
    return dict(kin=kin, q=q, B=B, P=P, ctr=ctr, r=float(np.linalg.norm(P - ctr, axis=1).max()), zmin=float(P[:, 2].min()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", type=int, default=900); ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--threads", type=int, default=12); ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated names")
    a = ap.parse_args()
    os.nice(10)
    rows = list(csv.DictReader(open(HERE / "data/render_list.csv")))
    H = {r["name"]: prep(r["urdf"]) for r in rows}
    rmax = max(h["r"] for h in H.values())
    dist = rmax / math.tan(math.atan(18.0 / LENS)) * 1.04          # 36 mm sensor: the largest hand just fits
    out = HERE / "renders"; out.mkdir(exist_ok=True)
    cam = dict(distance_m=round(dist, 4), lens_mm=LENS, elev=ELEV, azim=AZIM, curl=CURL, res=a.res, samples=a.samples,
               largest=max(H, key=lambda n: H[n]["r"]), px_per_mm_at_target=round(a.res / (2 * dist * 18.0 / LENS * 1000), 3))
    old = json.loads((out / "camera.json").read_text()) if (out / "camera.json").exists() else {}
    redo = a.overwrite or any(old.get(k) != cam[k] for k in ("distance_m", "res", "samples"))
    (out / "camera.json").write_text(json.dumps(cam, indent=1)); print(cam, flush=True)
    light_scale = max(2 * rmax, 0.08) / 0.25
    import bpy
    for k, r in enumerate(rows):
        n = r["name"]; dst = out / f"{n}.png"
        if (a.only and n not in a.only.split(",")) or (dst.exists() and not redo):
            continue
        h = H[n]; t0 = time.time()
        bl.setup_scene(preset="still", resolution=(a.res, a.res), table_z=h["zmin"] - 0.0004, light_scale=light_scale,
                       light_target=h["ctr"], device="CPU", samples=a.samples, **LOOKS["product"])
        sc = bpy.context.scene; sc.render.threads_mode = "FIXED"; sc.render.threads = a.threads
        if sc.cycles.denoiser == "OPTIX":
            sc.cycles.denoiser = "OPENIMAGEDENOISE"
        bl.add_urdf(r["urdf"], colours=r["colours"], q=h["q"], base_pose=h["B"])
        bl.orbit_camera(target=tuple(h["ctr"]), distance=dist, elev=ELEV, azim=AZIM, lens=LENS)
        bl.render(dst)
        print(f"[{k + 1}/{len(rows)}] {n} {time.time() - t0:.0f}s -> {dst}", flush=True)


if __name__ == "__main__":
    try:
        import bpy  # noqa: F401
    except ImportError:
        VP = R / "experiments/04dec_hand_renders/.venv_bpy/bin/python"
        os.execv(str(VP), [str(VP), *sys.argv])
    main()
