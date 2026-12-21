"""Cache every training design's shell clearance cap (shell_wmax.json next to its spec) on CPU, in parallel, before the
Isaac training process starts (no fork inside it -- the v15 gen-6 lesson). Promoted 17 Dec 2026 from
experiments/01dec_v16/precompute_shell_caps.py; reads _cap out of this package's shell_env.py without importing Isaac.

    python -m coevolution.coevolve.precompute_shell_caps <manifest.json> [workers]"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHELL = Path(__file__).with_name("shell_env.py")


def one(spec):
    src = SHELL.read_text()
    ns = {"os": __import__("os"), "Path": Path, "__name__": "caps"}
    exec(src[src.index("CAP_WIDTHS ="):src.index("def _ops")], ns)          # _cap without importing Isaac-side modules
    return ns["_cap"](spec)


def main(manifest: str, workers: int = 12) -> None:
    sys.path.insert(0, str(REPO))
    man = json.load(open(manifest))["hands"]
    todo = [str(REPO / h["spec"]) for h in man if not (REPO / h["spec"]).with_name("shell_wmax.json").exists()]
    if todo:
        with Pool(workers) as p:
            caps = p.map(one, todo, chunksize=8)
        print(f"[shell caps] {len(todo)} computed; mean {sum(caps) / len(caps):.1f} mm", flush=True)
    else:
        print("[shell caps] all cached", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
