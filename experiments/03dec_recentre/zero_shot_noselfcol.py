"""zero_shot_multi.py with ALL hand self-collisions off (3 Dec 2026, the user: "try a run where you turn off ALL self
collisions"). Same eval; the only change: after the hand USD is flattened, the articulation's
physxArticulation:enabledSelfCollisions is set False (as isaacsimenvs/inhand_olympics/tests/joint_range_check.py
--no-self-collision does). Hand-pen and hand-table contacts are untouched.
    .venv_isaacsim/bin/python experiments/03dec_recentre/zero_shot_noselfcol.py --hands ... --policies ... --results x.json [--envs N]"""
import argparse, json, os, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/30nov_evals"), str(R)]
import zero_shot_multi as Z  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", nargs="+", required=True); ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--envs", type=int, default=100); ap.add_argument("--seed", type=int, default=7400)
    ap.add_argument("--max-steps", type=int, default=30000); ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    from isaaclab.app import AppLauncher
    lp = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([]); la.headless = True
    app = AppLauncher(la).app  # noqa: F841
    import isaacsimenvs.inhand_olympics.scene as scene
    _flatten = scene.flatten_robot_usd

    def flatten_without_self_collision(*fa, **fk):
        path, root = _flatten(*fa, **fk)
        from pxr import Usd, UsdPhysics
        stage = Usd.Stage.Open(str(path)); n = 0
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.GetAttribute("physxArticulation:enabledSelfCollisions").Set(False); n += 1
        stage.GetRootLayer().Save(); print(f"[no-self-collision] {path}: {n} articulation(s) self-collision OFF", flush=True)
        return path, root
    scene.flatten_robot_usd = flatten_without_self_collision
    try:
        res = Z.run(args)
        out = Path(args.results); out.parent.mkdir(parents=True, exist_ok=True)
        allr = json.loads(out.read_text()) if out.exists() else {}
        for h, v in res.items():
            allr.setdefault(h, {"policies": {}})["policies"].update(v["policies"])
        out.write_text(json.dumps(allr, indent=1)); print(f"[zero-shot-noselfcol] -> {out}", flush=True)
    except Exception:
        import traceback; traceback.print_exc()
    os._exit(0)


if __name__ == "__main__":
    main()
