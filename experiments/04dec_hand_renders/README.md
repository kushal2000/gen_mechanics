# 04 Dec: photoreal hand renders (Blender Cycles)

Paper / website renders of grammar hands, plus the shared Blender look the zero-shot video agent also uses.

| Path | What |
|---|---|
| `../../plot_figures/_tools/blender_look.py` | the shared look: `setup_scene`, `add_urdf` (vendor / joint-kind colours), `set_link_poses`, `add_pen`, `add_goal_marker`, camera helpers, `render`. API documented at the top of the file |
| `../../plot_figures/_tools/render_hands.py` | CLI: URDF folders → transparent PNG stills (`--look product / table / white`), and contact sheets (`--sheet`) |
| `make_assets.py` | one generation → Fig. 1 inset renders + data + plot, and the design gallery (see its docstring) |
| `.venv_bpy/` | Python 3.11 + `bpy==4.2.*` (Blender 4.2 LTS as a module), numpy, trimesh, pycollada, pillow, scipy |
| `assets/hdri/` | HDRIs from Poly Haven, **CC0 1.0** (public domain, no attribution needed): `studio_small_09`, `brown_photostudio_02`, `photo_studio_loft_hall` (2k .hdr) |
| `tests/smoke.py` | grammar + Wuji + Allegro on the T-slot table; prints per-frame times |
| `candidates/candidates.png` / `.pdf` | the candidate looks side by side: A product (chosen for insets and gallery), B T-slot table, C white sweep, D look B with vendor colours. `make_candidates.sh` rebuilds it |

## Recreate the venv

```bash
cd experiments/04dec_hand_renders
uv venv -p 3.11 .venv_bpy
VIRTUAL_ENV=$PWD/.venv_bpy uv pip install "bpy==4.2.*" numpy trimesh scipy lxml pillow pycollada
```

## Regenerate a generation's assets (e.g. gen 29, once it has `policy.pth`)

```bash
.venv_isaacsim/bin/python experiments/04dec_hand_renders/make_assets.py --gen 29 --table-heroes
```

On a Slurm GPU node: `sbatch --export=ALL,GEN=29 experiments/04dec_hand_renders/render.sub`.

## Speed (RTX 6000 Ada, shared with other jobs)

- **`still` preset** (256 spp, OIDN): about 20 s for a 2000 px transparent still.
- **`fast` preset** (24 spp, OptiX denoiser, persistent data): 0.4–1 s for a 720p frame after the first one, and 1.0–1.2 s at 1080p (`tests/smoke.py OUT fast 1920x1080`).

## Choices

- **Product look** (insets, gallery): the world HDRI lights only the reflections (`world_diffuse=False`). The diffuse light comes from a warm key, an overhead softbox and a cool rim. The shadow catcher therefore gets one compact, soft drop shadow. With the HDRI also lighting diffusely, the catcher showed broad petal-shaped shadows far from the hand, even without the denoiser.
- **Pose:** flexion joints are at 0.3 of their positive range, and the palm normal points up on the side the fingers curl toward. The camera sits at 50° elevation and −35° azimuth in that palm frame, so every hand is shot the same way.
- **Colours:** links take the colour of the joint that moves them, using the `descriptors_v3.joint_kinds` rule: flexion steel blue, abduction terracotta, roll sage green. The palm is bead-blasted anodised aluminium, and each joint has a black anodised axle, so stacked zero-length knuckles still show.
