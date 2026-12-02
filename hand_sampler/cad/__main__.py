"""Generate a hand's printable kit from its genotype.

    python -m hand_sampler.cad --hand hand.json [--name NAME] [--out outputs/designs] [--tpu-tips]
    python -m hand_sampler.cad --commercial xhand_right

The kit is written to outputs/designs/NAME (and NAME.zip); NAME defaults to
the hand file's name (leap_1x.hand.json: leap_1x) or the commercial id.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hand_sampler.grammar.hand import hand_from_json

from .package import DESIGNS_DIR, generate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hand", type=Path, help="a hand_grammar genotype (JSON)")
    src.add_argument("--commercial", help="a conformed commercial hand's id (grammar_bench/conformed_hands.json)")
    ap.add_argument("--out", type=Path, default=DESIGNS_DIR)
    ap.add_argument("--name", default="", help="the kit's folder name (default: the hand file's name or the commercial id)")
    ap.add_argument("--tpu-tips", action="store_true",
                    help="fingertip cores under printed TPU covers (default: hard plastic fingertips; the kit's name ends _tpu)")
    a = ap.parse_args(argv)
    if a.hand is not None:
        hand = hand_from_json(a.hand.read_text())
        name = a.name or a.hand.name.split(".")[0]
    else:
        from hand_sampler.grammar import build_conformed as BC

        hand = BC.load()[a.commercial]["hand"]
        name = a.name or a.commercial
    kit = generate(hand, a.out, progress=lambda s: print(s, flush=True), name=name, tpu_tips=a.tpu_tips)
    print(kit.report.summary())
    print(f"kit: {kit.folder}  ({kit.zip_path}, {kit.seconds:.0f} s)")
    return 0 if kit.report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
