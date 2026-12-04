"""Vendor colours for the calibrated (cal2) commercial-hand URDFs (4 Dec 2026).

The cal2 URDFs keep each vendor's visual meshes but not always their colours. Each cal2 visual (link L, mesh M) gets:
  1. the cal2 URDF's own <material> (inline rgba, or a named top-level material),
  2. the traced vendor URDF's material for the same link name (else for the same mesh file stem),
  3. the mesh's .mtl (OBJ), dominant material by face count -- "native" when one OBJ carries several materials
     (LEAP's white-tipped fingertips), meaning: keep the importer's per-subset materials,
  4. the vendor .dae with the same stem (Tesollo: the cal2 URDF uses STL copies of its DAE visuals), dominant
     material by triangle count,
  5. VENDOR_DEFAULT_RGBA.

    .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/vendor_colours.py     # writes colour_maps/<hand>.json
"""
from __future__ import annotations

import json, re, sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
A = REPO / "assets/urdf"
VENDOR_URDF = {
    "wuji2": [A / "unified_dynamics_commercial_hands/wuji2/wuji2_left.urdf", A / "unified_commercial_hands/wuji2/vendor_left/wuji2_left.urdf"],
    "allegro": [A / "unified_commercial_hands/allegro/vendor_left/allegro_left.urdf"],
    "leap": [A / "unified_commercial_hands/leap/vendor_left/leap_left.urdf"],
    "xhand": [A / "unified_commercial_hands/xhand/vendor_left/xhand_left.urdf"],
    "tesollo": [A / "unified_commercial_hands/tesollo/vendor_left/tesollo_left.urdf"],
    "dex3": [A / "unified_commercial_hands/dex3/vendor_left/dex3_left.urdf"],
    "shadow": [A / "unified_commercial_hands/shadow/vendor_left/shadow_left.urdf"],
    "sharpa": [A / "kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"],
}
VENDOR_DEFAULT_RGBA = "0.62 0.63 0.65 1"
HANDS = {"wuji": "wuji2_gkc2", "allegro": "allegro_gkc2", "leap": "leap_gkc2", "xhand": "xhand_gkc2",
         "tesollo": "tesollo_gkc2", "dex3": "dex3_gkc2", "shadow": "shadow_gkc2", "sharpa": "sharpa_mcpaa_gkc2"}


def _fmt(v) -> str:
    return " ".join(f"{float(x):.4g}" for x in list(v)[:3]) + " 1"


def _urdf_materials(urdf: Path) -> tuple[dict, dict]:
    """({link: rgba}, {mesh stem: rgba}) from a URDF's visual materials."""
    root = ET.parse(urdf).getroot()
    named = {m.get("name"): m.find("color").get("rgba") for m in root.iter("material") if m.find("color") is not None}
    by_link, by_stem = {}, {}
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            m = vis.find("material")
            rgba = None
            if m is not None and m.find("color") is not None:
                rgba = m.find("color").get("rgba")
            elif m is not None and m.get("name") in named:
                rgba = named[m.get("name")]
            if rgba:
                by_link.setdefault(link.get("name"), rgba)
                mesh = vis.find(".//mesh")
                if mesh is not None:
                    by_stem.setdefault(Path(mesh.get("filename")).stem, rgba)
    return by_link, by_stem


def mtl_colour(obj: Path) -> str | None:
    try:
        txt = obj.read_text(errors="ignore")
    except OSError:
        return None
    mtl = re.search(r"^mtllib\s+(\S+)", txt, re.M)
    if not mtl or not (obj.parent / mtl.group(1)).exists():
        return None
    kd, cur = {}, None
    for line in (obj.parent / mtl.group(1)).read_text(errors="ignore").splitlines():
        p = line.split()
        if p[:1] == ["newmtl"]:
            cur = p[1]
        elif p[:1] == ["Kd"] and cur:
            kd[cur] = tuple(float(v) for v in p[1:4])
    faces, cur = {}, next(iter(kd), None)
    for line in txt.splitlines():
        if line.startswith("usemtl"):
            cur = line.split()[1]
        elif line.startswith("f ") and cur:
            faces[cur] = faces.get(cur, 0) + 1
    if not faces:
        return None
    if len(faces) > 1:
        return "native"
    best = max(faces, key=faces.get)
    return _fmt(kd[best]) if best in kd else None


def dae_colour(dae: Path) -> tuple[str | None, dict]:
    """(dominant diffuse rgba by triangle count, {rgba: triangles})."""
    try:
        import collada
        d = collada.Collada(str(dae), ignore=[collada.common.DaeUnsupportedError, collada.common.DaeBrokenRefError])
    except Exception:
        return None, {}
    tri = {}
    for geom in d.scene.objects("geometry"):
        for prim in geom.primitives():
            try:
                diff = prim.material.effect.diffuse
            except AttributeError:
                continue
            if isinstance(diff, tuple):
                k = _fmt(diff); tri[k] = tri.get(k, 0) + len(prim)
    return (max(tri, key=tri.get) if tri else None), tri


def colour_map(spec_path: str) -> dict:
    """{visual prim name (mesh stem, USD-safe): {"rgba", "source", "link", "mesh"}} for a cal2 spec."""
    spec = json.loads((REPO / spec_path).read_text())
    urdf = Path(spec["urdf"]); urdf = urdf if urdf.is_absolute() else REPO / urdf
    vendor = Path(spec_path).name.split("_")[0]
    cal_link, cal_stem = _urdf_materials(urdf)
    v_link, v_stem = {}, {}
    for vu in VENDOR_URDF.get(vendor, []):
        if vu.exists():
            bl, bs = _urdf_materials(vu)
            for k, v in bl.items():
                v_link.setdefault(k, v)
            for k, v in bs.items():
                v_stem.setdefault(k, v)
    dae_dirs = [vu.parent / "meshes" for vu in VENDOR_URDF.get(vendor, [])]
    root = ET.parse(urdf).getroot()
    named = {m.get("name"): m.find("color").get("rgba") for m in root.iter("material") if m.find("color") is not None}
    out = {}
    for link in root.findall("link"):
        L = link.get("name")
        for vis in link.findall("visual"):
            mesh = vis.find(".//mesh")
            if mesh is None:
                continue
            fn = mesh.get("filename"); stem = Path(fn).stem
            p = Path(fn) if Path(fn).is_absolute() else urdf.parent / fn
            m = vis.find("material")
            rgba, src = None, None
            if m is not None and m.find("color") is not None:
                rgba, src = m.find("color").get("rgba"), "cal2 urdf rgba"
            elif m is not None and m.get("name") in named:
                rgba, src = named[m.get("name")], "cal2 urdf named material"
            elif L in v_link:
                rgba, src = v_link[L], "vendor urdf rgba (link)"
            elif stem in v_stem:
                rgba, src = v_stem[stem], "vendor urdf rgba (mesh)"
            elif p.suffix.lower() == ".obj" and mtl_colour(p):
                rgba, src = mtl_colour(p), f"mtl {p.name}"
            else:
                dae = next((dd / f"{stem}.dae" for dd in dae_dirs if (dd / f"{stem}.dae").exists()), None)
                if dae is not None:
                    rgba, tri = dae_colour(dae)
                    src = f"dae {dae.name} {tri}"
            name = re.sub(r"[^A-Za-z0-9_]", "_", stem)
            name = name if not name[:1].isdigit() else "_" + name
            out[name] = {"rgba": rgba or VENDOR_DEFAULT_RGBA, "source": src or "default", "link": L, "mesh": str(p)}
    return out


if __name__ == "__main__":
    d = HERE / "colour_maps"; d.mkdir(exist_ok=True)
    for h, stem in HANDS.items():
        cm = colour_map(f"debug_outputs/recentre_03dec/cal2/{stem}.spec.json")
        (d / f"{h}.json").write_text(json.dumps(cm, indent=1))
        summ = {}
        for v in cm.values():
            summ.setdefault((v["rgba"], v["source"].split(" {")[0].split(" ll_")[0]), 0)
            summ[(v["rgba"], v["source"].split(" {")[0].split(" ll_")[0])] += 1
        print(h, {f"{k[0]} <- {k[1]}": n for k, n in summ.items()})
