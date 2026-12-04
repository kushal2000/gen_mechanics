"""Static q = 0 joint-token pools of the v15 (evo_xsec g19) and v16 (evo_shell_motor g18) training hands, Kit-free FK
(tok.tokens, validated against obs_ood/obs.npz). -> debug_outputs/recentre_03dec/repair/allegro/pool_<run>.npz
    .venv_isaacsim/bin/python pool.py [n_hands]"""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); from tok import tokens, R  # noqa: E402
O = R / "debug_outputs/recentre_03dec/repair/allegro"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
for run, man in (("v15", "debug_outputs/coevolve/v15/evo_xsec/gen_0019/manifest.json"), ("v16", "debug_outputs/coevolve/v16/evo_shell_motor/gen_0018/manifest.json")):
    hs = random.Random(0).sample(json.loads((R / man).read_text())["hands"], N)
    toks, hid, cells, kinds = [], [], [], []
    for i, h in enumerate(hs):
        try:
            X, s = tokens(R / h["spec"])
        except Exception as e:
            print("skip", h["id"], e); continue
        toks.append(X); hid += [i] * len(X); cells.append(h["cell"])
    np.savez_compressed(O / f"pool_{run}.npz", tok=np.concatenate(toks), hid=np.array(hid), cells=np.array(cells))
    print(run, len(cells), "hands", len(hid), "joints")
