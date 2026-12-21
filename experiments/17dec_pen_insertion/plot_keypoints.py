"""Explainer figure: v16's on-axis pen keypoints vs Play2Perfect/SimToolReal corner keypoints, and what roll does to
each (17 Dec 2026). Writes debug_outputs/17dec_pen_insertion/figures/keypoints_axis_vs_corners.{png,pdf}."""
import os

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

L, W = 100.0, 30.0                       # mm: pen length, square section side
CLR = 0.5                                # mm per side
AXIS = np.array([[L / 2, 0, 0], [L / 6, 0, 0], [-L / 6, 0, 0], [-L / 2, 0, 0]])
CORN = np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]]) * np.array([L / 2, W / 2, W / 2])
BLUE, ORANGE, GREY = "#1f5fa8", "#e07b16", "#9a9aa2"
OUT = "debug_outputs/17dec_pen_insertion/figures"


def roll(p, deg):
    t = np.radians(deg)
    r = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return p @ r.T


def box_faces(deg):
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.array([L / 2, W / 2, W / 2])
    s = roll(s, deg)
    idx = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return [s[i] for i in idx]


def draw_pen(ax, deg, alpha=0.12, edge=GREY):
    ax.add_collection3d(Poly3DCollection(box_faces(deg), facecolor="#c8c8d0", edgecolor=edge, alpha=alpha, lw=0.8))


def setup3d(ax, title):
    ax.set_title(title, fontsize=11)
    for f in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        f(-55, 55)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-58)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel("pen axis", labelpad=-10, fontsize=9)


def square(deg, half):
    c = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]]) * half
    t = np.radians(deg)
    return c @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])


def end_on(ax, deg, kp, colour, title, moved):
    h = W / 2 + CLR
    ax.fill([-24, 24, 24, -24], [-24, -24, 24, 24], color="#e6e6ea", zorder=0)
    ax.fill(*square(0, h).T, color="white", zorder=1)                       # the hole
    ax.plot(*square(0, h).T, color="k", lw=1.2, zorder=2)
    ok = deg <= 1.9
    ax.plot(*square(deg, W / 2).T, color=("#2a9d5c" if ok else "#c0392b"), lw=2, zorder=3)  # pen section
    if kp is CORN:
        p0 = kp[:, 1:]
        p1 = roll(kp, deg)[:, 1:]
        if moved:
            ax.scatter(*p0.T, s=55, facecolor="none", edgecolor=colour, lw=1.2, zorder=4)
            for a, b in zip(p0, p1):
                ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=colour, lw=1.2), zorder=5)
        ax.scatter(*p1.T, s=55, color=colour, zorder=6)
    else:
        ax.scatter([0], [0], s=90, color=colour, zorder=6)
        ax.annotate("all 4 points\nhere, at any roll", (0, 0), (2, -6), fontsize=8, color=colour)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-24, 24); ax.set_ylim(-28.5, 24); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0, -27.5, ("fits" if ok else "jams on the rim") + f" (roll {deg}°)", ha="center", fontsize=9,
            color=("#2a9d5c" if ok else "#c0392b"))


def main():
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(13, 8.4))
    ax = fig.add_subplot(2, 3, 1, projection="3d"); setup3d(ax, "Today (v15/v16): 4 points ON THE AXIS")
    draw_pen(ax, 0); ax.scatter(*AXIS.T, s=45, color=BLUE, depthshade=False)
    ax = fig.add_subplot(2, 3, 2, projection="3d"); setup3d(ax, "Proposed: 4 bounding-box CORNERS\n(Play2Perfect / SimToolReal)")
    draw_pen(ax, 0); ax.scatter(*CORN.T, s=45, color=ORANGE, depthshade=False)
    ax = fig.add_subplot(2, 3, 3, projection="3d"); setup3d(ax, "Roll the pen 30° about its axis")
    draw_pen(ax, 0, alpha=0.04, edge="#d0d0d6"); draw_pen(ax, 30)
    ax.scatter(*AXIS.T, s=45, color=BLUE, depthshade=False, label="axis points: don't move")
    ax.scatter(*CORN.T, s=40, facecolor="none", edgecolor=ORANGE, depthshade=False)
    ax.scatter(*roll(CORN, 30).T, s=45, color=ORANGE, depthshade=False, label="corners: move ~11 mm")
    for a, b in zip(CORN, roll(CORN, 30)):
        ax.plot(*np.stack([a, b]).T, color=ORANGE, lw=1)
    ax.legend(loc="lower center", fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.08))

    end_on(fig.add_subplot(2, 3, 4), 0, AXIS, BLUE, "Looking down the pen into the 0.5 mm hole:\naxis points, roll 0°", False)
    end_on(fig.add_subplot(2, 3, 5), 23, AXIS, BLUE, "axis points, roll 23° (v16's median)\n— the policy sees the same thing", False)
    end_on(fig.add_subplot(2, 3, 6), 23, CORN, ORANGE, "corner points, roll 23°\n— the policy can see the roll", True)

    fig.text(0.5, 0.015,
             "Square pen 100 × 30 × 30 mm; hole 31 × 31 mm (0.5 mm per side) fits only within ±1.9° of roll (mod 90°).  "
             "Split eval under way: observe axis points, score success/reward with corners.",
             ha="center", fontsize=9.5, color="#333")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/keypoints_axis_vs_corners.{ext}", dpi=170)
    print(f"{OUT}/keypoints_axis_vs_corners.png")


if __name__ == "__main__":
    main()
