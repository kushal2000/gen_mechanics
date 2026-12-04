# Notes for blender_look.py (from the zero-shot video renders, 4 Dec)

No change is blocking. Things the replay renderer (`replay_blender.py`) works around:

1. **Box pen.** The v15 pen-repose task uses `pen.shape = box` (length x diameter x diameter), so `add_pen` /
   `add_goal_marker` (capsules) don't match the sim. `replay_blender.box_obj` builds the box from the private helpers
   `bl._prim("box")`, `bl._mesh_obj`, `bl.pbr`. A `shape="box"` option on `add_pen` / `add_goal_marker` would let
   us drop that.
2. **Merged links.** Isaac's URDF importer merges fixed-joint links (Allegro `link_*_tip`, Wuji `*_tip_sensor_frame`),
   so they have no recorded pose. `Replay.link_poses` fills them with `Hand.fk(q)` anchored on a recorded link.
   A `Robot.set_link_poses(poses, fill_fixed=True)` option would do the same.
3. **Colour sources the cal2 URDFs lose.** Dex3's cal2 URDF names a material it never defines; Tesollo's cal2
   visuals are STL copies of its DAE meshes. `make_render_urdfs.py` writes render-only copies, with the vendor rgba
   added and the DAE meshes swapped back in.
