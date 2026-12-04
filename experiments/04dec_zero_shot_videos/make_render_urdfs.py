"""Render-only copies of the 8 calibrated (cal2) hand URDFs with each vendor's own visual colours (4 Dec 2026).

The cal2 URDFs are what the policy is evaluated on: same links, joints and visual meshes as Isaac. They keep the
vendor's materials only partly (Dex3 names a material it does not define; Tesollo's visuals are STL copies of its
DAE meshes). Each copy here changes visuals only:
  * a visual with no colour of its own gets the traced vendor URDF's rgba for the same link (else the same mesh stem);
  * an STL visual with a vendor .dae of the same stem (Tesollo; identical geometry, checked by bounds) is pointed at
    the .dae, so its own multi-material colours load (Blender's add_urdf reads .dae / .mtl materials);
  * .obj visuals keep their .mtl (Allegro black + white tips, LEAP, Shadow);
  * mesh paths made absolute.
Precedence therefore matches blender_look.add_urdf(colours="vendor"): URDF rgba, then .mtl, then .dae.

    python3 experiments/04dec_zero_shot_videos/make_render_urdfs.py      -> render_urdfs/<hand>.urdf
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
import sys; sys.path.insert(0, str(HERE))  # noqa: E702
from vendor_colours import HANDS, VENDOR_URDF, _urdf_materials  # noqa: E402


def main() -> None:
    out = HERE / "render_urdfs"; out.mkdir(exist_ok=True)
    for h, stem in HANDS.items():
        spec = json.loads((REPO / f"debug_outputs/recentre_03dec/cal2/{stem}.spec.json").read_text())
        urdf = REPO / spec["urdf"]
        vendor = stem.split("_")[0]
        v_link, v_stem = {}, {}
        for vu in VENDOR_URDF[vendor]:
            if vu.exists():
                bl, bs = _urdf_materials(vu)
                for k, v in bl.items():
                    v_link.setdefault(k, v)
                for k, v in bs.items():
                    v_stem.setdefault(k, v)
        dae_dirs = [vu.parent / "meshes" for vu in VENDOR_URDF[vendor]]
        tree = ET.parse(urdf); root = tree.getroot()
        named = {m.get("name"): m.find("color") for m in root.findall("material") if m.find("color") is not None}
        log = {"rgba_added": 0, "dae_swapped": 0}
        for link in root.findall("link"):
            for vis in link.findall("visual"):
                mesh = vis.find(".//mesh")
                if mesh is not None:
                    fn = mesh.get("filename")
                    p = Path(fn) if Path(fn).is_absolute() else (urdf.parent / fn)
                    p = p.resolve()
                    if p.suffix.lower() == ".stl":
                        dae = next((d / f"{p.stem}.dae" for d in dae_dirs if (d / f"{p.stem}.dae").exists()), None)
                        if dae is not None:
                            p = dae; log["dae_swapped"] += 1
                    mesh.set("filename", str(p))
                m = vis.find("material")
                has = m is not None and (m.find("color") is not None or m.get("name") in named)
                if has:
                    continue
                st = Path(mesh.get("filename")).stem if mesh is not None else None
                rgba = v_link.get(link.get("name")) or (v_stem.get(st) if st else None)
                if rgba:
                    if m is not None:
                        vis.remove(m)
                    m = ET.SubElement(vis, "material", name=f"vendor_{link.get('name')}")
                    ET.SubElement(m, "color", rgba=rgba); log["rgba_added"] += 1
        tree.write(out / f"{h}.urdf")
        print(h, urdf.name, log)


if __name__ == "__main__":
    main()
