"""Fig. 5 panel 3 (qualitative extended rollouts) pointer (4 Dec 2026). Nothing is rendered here: the zero-shot videos
are rendered for Fig. 1 by another job into plot_figures/01_splash/zero_shot/videos/ (clips) and videos/extended/
(full-length episodes + filmstrip PNGs). This script inventories them and writes
plot_figures/data/zero_shot_transfer/qualitative/qualitative.md + assets.csv (hand, kind, goals, path), recommending
per hand the asset with the most goals. Re-run after the renders land.
    python3 plot_figures/data/zero_shot_transfer/_build/build_qualitative.py      (repo root)"""
import csv, re
from pathlib import Path

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
VID = R / "plot_figures/01_splash/zero_shot/videos"
OUT = R / "plot_figures/data/zero_shot_transfer/qualitative"
HANDS = [("wuji", "wuji2", "Wuji"), ("allegro", "allegro", "Allegro"), ("leap", "leap", "LEAP"), ("xhand", "xhand", "XHand"),
         ("tesollo", "tesollo", "Tesollo"), ("dex3", "dex3", "Dex3"), ("shadow", "shadow", "Shadow"), ("sharpa", "sharpa", "SHARPA")]


def hand_of(name: str):
    for h, prefix, _ in HANDS:
        if name.startswith(prefix):
            return h
    return ""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    if VID.exists():
        for f in sorted(p for p in VID.rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".gif", ".png", ".webm", ".pdf")
                   and "check" not in p.relative_to(VID).parts[0]):     # skip render test folders (colour_check)
            rel = f.relative_to(VID)
            kind = ("extended_" if rel.parts[0] == "extended" else "clip_") + ("filmstrip" if f.suffix.lower() == ".png" else "video")
            m = re.search(r"(\d+)goals", f.name)
            rows.append({"hand": hand_of(f.name), "kind": kind, "goals": int(m.group(1)) if m else "",
                         "path": str(f.relative_to(R)), "size_MB": round(f.stat().st_size / 1e6, 2)})
    with open(OUT / "assets.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["hand", "kind", "goals", "path", "size_MB"]); w.writeheader(); w.writerows(rows)
    ext = [r for r in rows if r["kind"].startswith("extended")]
    L = ["# Fig. 5, panel 3: qualitative extended rollouts (pointer only)", "",
         "Nothing is rendered for Fig. 5. The panel reuses the zero-shot renders made for Fig. 1 (ours, v15 MAP-Elites "
         "`v15/evo_xsec`, on the cal2 calibrated hands, sampled actions; see `plot_figures/01_splash/README.md` for the "
         "generation and render settings).", "",
         "- Clips: `plot_figures/01_splash/zero_shot/videos/<hand>_colour_epNN_<K>goals.mp4`",
         "- Full-length episodes and filmstrip PNGs: `plot_figures/01_splash/zero_shot/videos/extended/`",
         "- Inventory of every asset found: `assets.csv` (this folder; `goals` parsed from the file name).", "",
         f"**Status when this file was built:** {len(rows)} assets, {len(ext)} of them in `videos/extended/`."
         + ("" if ext else " The extended renders had not landed yet; re-run `_build/build_qualitative.py` (or `_build/build_all.sh`)."), "",
         "## Which asset to use per hand", "",
         "Rule: prefer an `extended/` filmstrip (static figure) of the episode with the most goals; else the extended video; "
         "else the longest-goal clip. Goals are zero-shot, so a 'good' episode here is a few goals, not 50.", "",
         "| Hand | Recommended asset | Goals | Other assets |", "|---|---|---|---|"]
    order = {"extended_filmstrip": 0, "extended_video": 1, "clip_filmstrip": 2, "clip_video": 3}
    for h, _, name in HANDS:
        mine = [r for r in rows if r["hand"] == h]
        if not mine:
            L.append(f"| {name} | (none yet) | | |"); continue
        best = sorted(mine, key=lambda r: (order[r["kind"]], -(r["goals"] or 0)))[0]
        L.append(f"| {name} | `{best['path']}` | {best['goals']} | {len(mine) - 1} |")
    (OUT / "qualitative.md").write_text("\n".join(L) + "\n")
    print(f"{(OUT / 'qualitative.md').relative_to(R)}: {len(rows)} assets ({len(ext)} extended)")


if __name__ == "__main__":
    main()
