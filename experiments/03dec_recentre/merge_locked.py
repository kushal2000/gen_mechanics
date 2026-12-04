"""Merge locked (fixed) joints that sit INSIDE a finger chain into the previous link (3 Dec 2026, the user: "lock a joint
and combine the link length with previous"). The joint tokens' link vector runs from a joint to the next joint in
hand_joint_names whose PARENT link is this joint's child (design_space.joint_axes_and_link_vectors); a fixed joint in
between breaks that and the token reads 0 mm -- the headline SHARPA's thumb CMC_FE (CMC_AA locked) showed a 0 mm link
where its ~66 mm metacarpal is. Here each fixed joint P -(F)-> C whose child C carries further hand joints is removed and
C folded into P: C's visuals / collisions re-expressed in P's frame (origin composed with F's), inertials combined
(mass, centre of mass, parallel-axis inertia), C's child joints re-parented to P with composed origins, C renamed to P in
the spec (adjacent_links, fingertip bodies). Same physics (Isaac merges fixed joints at import anyway); only the token.
    python3 experiments/03dec_recentre/merge_locked.py <in.spec.json> <out.spec.json>"""
import copy, json, sys
from pathlib import Path
import numpy as np, xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Rot
R = Path(__file__).resolve().parents[2]

def T_of(el):
    o = el.find("origin") if el is not None else None
    xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
    rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    T = np.eye(4); T[:3, :3] = Rot.from_euler("xyz", rpy).as_matrix(); T[:3, 3] = xyz; return T

def set_T(el, T):
    o = el.find("origin")
    if o is None: o = ET.SubElement(el, "origin")
    o.set("xyz", " ".join(f"{v:.9g}" for v in T[:3, 3])); o.set("rpy", " ".join(f"{v:.9g}" for v in Rot.from_matrix(T[:3, :3]).as_euler("xyz")))

def merge(spec_in, spec_out):
    s = json.loads(Path(spec_in).read_text()); urdf = R / s["urdf"]; t = ET.parse(urdf); root = t.getroot()
    for m in root.iter("mesh"):
        fn = m.get("filename")
        if fn and not fn.startswith(("/", "package:")): m.set("filename", str((urdf.parent / fn).resolve()))
    hand = set(s["hand_joint_names"]); merged = {}
    while True:
        J = {j.get("name"): j for j in root.findall("joint")}
        kids = {}
        for j in J.values(): kids.setdefault(j.find("parent").get("link"), []).append(j)
        def has_hand_below(link):
            st = [link]
            while st:
                l = st.pop()
                for j in kids.get(l, []):
                    if j.get("name") in hand: return True
                    st.append(j.find("child").get("link"))
            return False
        cand = [j for j in J.values() if j.get("type") == "fixed" and j.find("parent").get("link") != s["palm_body"]
                and has_hand_below(j.find("child").get("link"))]
        if not cand: break
        F = cand[0]; P, C = F.find("parent").get("link"), F.find("child").get("link"); TF = T_of(F)
        Lp, Lc = root.find(f"link[@name='{P}']"), root.find(f"link[@name='{C}']")
        for k in ("visual", "collision"):
            for el in Lc.findall(k):
                e2 = copy.deepcopy(el); set_T(e2, TF @ T_of(el)); Lp.append(e2)
        ip, ic = Lp.find("inertial"), Lc.find("inertial")
        if ic is not None:
            def get(i, T0):
                m = float(i.find("mass").get("value")); Ti = T0 @ T_of(i); a = i.find("inertia")
                I = np.array([[float(a.get("ixx")), float(a.get("ixy")), float(a.get("ixz"))], [float(a.get("ixy")), float(a.get("iyy")), float(a.get("iyz"))], [float(a.get("ixz")), float(a.get("iyz")), float(a.get("izz"))]])
                return m, Ti[:3, 3], Ti[:3, :3] @ I @ Ti[:3, :3].T
            parts = [get(ic, TF)] + ([get(ip, np.eye(4))] if ip is not None else [])
            M = sum(p[0] for p in parts); com = sum(p[0] * p[1] for p in parts) / M
            I = sum(p[2] + p[0] * ((p[1] - com) @ (p[1] - com) * np.eye(3) - np.outer(p[1] - com, p[1] - com)) for p in parts)
            if ip is not None: Lp.remove(ip)
            ni = ET.SubElement(Lp, "inertial"); T = np.eye(4); T[:3, 3] = com; set_T(ni, T)
            ET.SubElement(ni, "mass", value=f"{M:.9g}")
            ET.SubElement(ni, "inertia", ixx=f"{I[0,0]:.9g}", ixy=f"{I[0,1]:.9g}", ixz=f"{I[0,2]:.9g}", iyy=f"{I[1,1]:.9g}", iyz=f"{I[1,2]:.9g}", izz=f"{I[2,2]:.9g}")
        for j in kids.get(C, []):
            j.find("parent").set("link", P); set_T(j, TF @ T_of(j))
        root.remove(F); root.remove(Lc); merged[C] = P
    out = Path(spec_out).resolve(); u = out.parent / (out.name.replace(".spec.json", ".urdf")); t.write(u, xml_declaration=True, encoding="utf-8")
    ren = lambda b: merged.get(b, b)
    adj = {}
    for a, bs in s.get("adjacent_links", {}).items():
        for b in bs:
            if ren(a) != ren(b): adj.setdefault(ren(a), set()).add(ren(b)); adj.setdefault(ren(b), set()).add(ren(a))
    s["adjacent_links"] = {k: sorted(v) for k, v in adj.items()}
    s["fingertip_body_names"] = [ren(b) for b in s["fingertip_body_names"]]
    s["urdf"] = str(u.relative_to(R)); s["notes_merge"] = f"3 Dec: mid-chain locked joints merged into the previous link: {merged}"
    out.write_text(json.dumps(s, indent=1)); return merged

if __name__ == "__main__":
    print(merge(sys.argv[1], sys.argv[2]))
