"""v16: cache every training design's shell clearance cap (shell_wmax.json next to its spec) on CPU, in parallel, before
the Isaac training process starts (no fork inside it -- the v15 gen-6 lesson).
    python experiments/01dec_v16/precompute_shell_caps.py <manifest.json> [workers]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(Path(__file__).parent), str(REPO / "experiments/30nov_v15"), str(REPO / "experiments/28nov_all_fingers")]


def one(spec):
    src = open(Path(__file__).parent / "shell_env.py").read()
    ns = {"os": __import__("os"), "Path": Path, "__name__": "caps"}
    exec(src[src.index("CAP_WIDTHS ="):src.index("def _ops")], ns)          # _cap without importing Isaac-side modules
    return ns["_cap"](spec)


if __name__ == "__main__":
    man = json.load(open(sys.argv[1]))["hands"]
    todo = [str(REPO / h["spec"]) for h in man if not (REPO / h["spec"]).with_name("shell_wmax.json").exists()]
    if todo:
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 12) as p:
            caps = p.map(one, todo, chunksize=8)
        print(f"[shell caps] {len(todo)} computed; mean {sum(caps) / len(caps):.1f} mm", flush=True)
    else:
        print("[shell caps] all cached", flush=True)
