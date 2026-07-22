"""Paper 2, Figure (test phase), v2: stacked inference on held-out real images.

Redesign notes:
  * corrected stage order: image -> five fold-averaged architecture maps
    -> per-architecture temperature calibration (novelty 2, amber + badge)
    -> per-pixel meta-learner (violet) -> stacked mask (green), matching
    the training figure and Figure 1
  * champion (SandBoilNet) highlighted as in Figures 1/5/6
  * metrics separated from the mask box (a mask is not a metric)
  * no em-dashes; fonts sized for \\columnwidth
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).parent
INK = "#0f172a"
MUTED = "#64748b"
SLATE = ("#f8fafc", "#475569")
BLUE = ("#eff6ff", "#1d4ed8")
AMBER = ("#fef3c7", "#b45309")
VIOLET = ("#f5f3ff", "#6d28d9")
GREEN = ("#dcfce7", "#15803d")


def box(ax, cx, cy, w, h, t, *, fc=SLATE[0], ec=SLATE[1], fs=8.8, bold=False, lw=1.2):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=1.2",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(cx, cy, t, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", color=INK, zorder=3)


def badge(ax, cx, cy, text):
    w = 1.8 + 1.35 * len(text)
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - 1.7), w, 3.4,
                                boxstyle="round,pad=0.02,rounding_size=1.7",
                                fc=AMBER[1], ec=AMBER[1], lw=0, zorder=4))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.8,
            weight="bold", color="white", zorder=5)


def arr(ax, p1, p2, *, c="#475569", lw=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                                 connectionstyle=f"arc3,rad={rad}",
                                 color=c, lw=lw, shrinkA=2, shrinkB=2, zorder=1))


def main():
    fig, ax = plt.subplots(figsize=(8.0, 6.2), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(4, 84)
    ax.axis("off")

    ax.text(50, 81, "Test time: stacked inference on held-out real images",
            ha="center", fontsize=13.4, weight="bold", color=INK)
    ax.text(50, 76.6, "evaluated on the 51 held-out real images; "
            "synthetic data is never used at test time",
            ha="center", fontsize=9.2, style="italic", color="#475569")

    # ---- input -----------------------------------------------------------
    box(ax, 50, 69, 44, 7, "Held-out test image  (one of 51, real)",
        fc=BLUE[0], ec=BLUE[1], fs=9.2, bold=True)

    # ---- five fold-averaged architecture maps ----------------------------
    xs = [11.5, 30.75, 50, 69.25, 88.5]
    names = ["SandBoilNet", "SegFormer", "FPN", "U-Net++", "DeepLabV3+"]
    for x, n in zip(xs, names):
        champ = (n == "SandBoilNet")
        box(ax, x, 56, 17.5, 9, f"{n}\naverage of\nits 5 fold models",
            fc=("#e2e8f0" if champ else SLATE[0]), ec=SLATE[1],
            fs=7.8, bold=champ, lw=1.6 if champ else 1.0)
        arr(ax, (50 + (x - 50) * 0.28, 65.4), (x, 60.9), c="#94a3b8", lw=0.95,
            rad=0.06 if x < 50 else (-0.06 if x > 50 else 0.0))

    # ---- calibration (novelty 2) -----------------------------------------
    cy = 41.5
    box(ax, 50, cy, 66, 8,
        "apply the temperature scalars $T_a$ fitted at training\n"
        "five calibrated probability maps",
        fc=SLATE[0], ec=SLATE[1], fs=8.8, lw=1.2)
    for x in xs:
        arr(ax, (x, 51.3), (50 + (x - 50) * 0.42, cy + 4.3), c="#94a3b8", lw=0.95,
            rad=-0.05 if x < 50 else (0.05 if x > 50 else 0.0))

    # ---- meta-learner ----------------------------------------------------
    my = 27.5
    box(ax, 50, my, 42, 9.5, "Per-pixel\nlogistic-regression meta-learner",
        fc=VIOLET[0], ec=VIOLET[1], fs=9.2, bold=True)
    arr(ax, (50, cy - 4.2), (50, my + 5.0))

    # ---- output ----------------------------------------------------------
    oy = 14.5
    box(ax, 50, oy, 58, 7.5, "Final stacked mask  (tuned threshold)",
        fc=GREEN[0], ec=GREEN[1], fs=9.2, bold=True, lw=1.6)
    arr(ax, (50, my - 5.0), (50, oy + 4.0), c=GREEN[1], lw=1.5)
    ax.text(50, 7.6, "reported on all 51 held-out images: IoU, Dice, balanced accuracy",
            ha="center", fontsize=8.4, style="italic", color=MUTED)

    fig.savefig(HERE / "stacking_test.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(HERE / "stacking_test.png", bbox_inches="tight", pad_inches=0.06, dpi=200)
    print("wrote stacking_test.pdf / .png")


if __name__ == "__main__":
    main()
