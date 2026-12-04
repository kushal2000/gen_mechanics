"""Interactive hand viewer (3 Dec 2026, the user: "a viser viewer that lets me play with sharpa joints"). One slider per
actuated joint (degrees, within its limits), a hand dropdown (SHARPA with every joint incl. thumb CMC_AA and pinky CMC /
Wuji), visual vs collision meshes, presets. The scene is in the policy's palm frame: origin = the finger-base palm
centre (the grammar rule; where the wrist holds the hand over the pen), red / green / blue axes = n (grasp normal,
toward the pen) / w / l (along the fingers); the pen as a grey box 135 mm along n.
    .venv_isaacsim/bin/python experiments/03dec_recentre/viser_hand.py [--port 8080]"""
import argparse, math, sys, time
from pathlib import Path
import numpy as np, viser, yourdfpy
from viser.extras import ViserUrdf
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R)]
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
import make_fb  # noqa: E402
HANDS = {"SHARPA (all joints)": "sharpa_left_uniform_handonly_canonmount", "Wuji": "wuji2_left_uniform_handonly_canoncmount"}


def frame(ref):
    """(palm-frame rotation B: rows n, w, l in palm-body coords; finger-base centre in palm-body coords, m)."""
    s = get_robot_spec(ref); kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]
    B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    cen, _, _ = make_fb.finger_base_frame(ref)                     # (n, w, l) mm relative to c
    return s, B, c + (cen @ B) / 1000.0


def rot_to_wxyz(Rm):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(Rm).as_quat(); return (q[3], q[0], q[1], q[2])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8080); a = ap.parse_args()
    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction("-x")
    state = {"urdf": None, "sliders": [], "names": []}
    gui_hand = server.gui.add_dropdown("Hand", tuple(HANDS), initial_value="SHARPA (all joints)")
    gui_col = server.gui.add_checkbox("Show collision meshes", False)
    folder = {"f": None}

    def load(name):
        ref = HANDS[name]; s, B, cen = frame(ref)
        for sl in state["sliders"]: sl.remove()
        if folder["f"] is not None: folder["f"].remove()
        state["sliders"].clear()
        # world = palm frame: x = n, y = w, z = l; the URDF root (palm body) placed so the finger-base centre is at 0
        root = server.scene.add_frame("/hand", wxyz=rot_to_wxyz(B), position=tuple(-(B @ cen)), show_axes=False)
        r = yourdfpy.URDF.load(s.urdf_path, load_meshes=True, build_scene_graph=True, load_collision_meshes=True, build_collision_scene_graph=True)
        state["urdf"] = ViserUrdf(server, r, root_node_name="/hand", load_meshes=True, load_collision_meshes=True)
        state["urdf"].show_visual = not gui_col.value; state["urdf"].show_collision = gui_col.value
        server.scene.add_frame("/palm_centre", axes_length=0.05, axes_radius=0.002)
        server.scene.add_box("/pen", dimensions=(0.012, 0.012, 0.135), color=(120, 120, 120), position=(0.135, 0.0, 0.0))
        names = [n for n in state["urdf"].get_actuated_joint_names()]
        limits = state["urdf"].get_actuated_joint_limits()
        f = server.gui.add_folder(f"Joints ({len(names)})"); folder["f"] = f
        with f:
            for n in names:
                lo, hi = limits[n]; lo = -math.pi if lo is None else lo; hi = math.pi if hi is None else hi
                sl = server.gui.add_slider(n, min=math.degrees(lo), max=math.degrees(hi), step=1.0,
                                           initial_value=float(np.clip(0.0, math.degrees(lo), math.degrees(hi))))
                sl.on_update(lambda _: update()); state["sliders"].append(sl)
        state["names"] = names; update()

    def update():
        if state["urdf"] is None: return
        state["urdf"].update_cfg(np.radians([s.value for s in state["sliders"]]))

    def preset(vals):
        for n, sl in zip(state["names"], state["sliders"]):
            v = vals.get(n, 0.0); sl.value = float(np.clip(v, sl.min, sl.max))
        update()

    gui_hand.on_update(lambda _: load(gui_hand.value))
    @gui_col.on_update
    def _(_):
        if state["urdf"] is not None:
            state["urdf"].show_visual = not gui_col.value; state["urdf"].show_collision = gui_col.value
    b_rest = server.gui.add_button("Preset: rest (all 0)"); b_rest.on_click(lambda _: preset({}))
    b_opp = server.gui.add_button("Preset: SHARPA thumb opposed (CMC_FE 60)")
    b_opp.on_click(lambda _: preset({"left_1_thumb_CMC_FE": 60.0, "left_thumb_MCP_FE": 20.0}))
    b_grasp = server.gui.add_button("Preset: all joints +45")
    b_grasp.on_click(lambda _: preset({n: 45.0 for n in state["names"]}))
    load(gui_hand.value)
    print(f"viser hand viewer on port {a.port}", flush=True)
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
