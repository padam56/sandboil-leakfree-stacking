"""Paper 2 schematic, v3: synthetic hard-negative mining as a curriculum.

Conceptual redesign: instead of a vertical pipeline of boxes, the figure
shows the IDEA of the method: the frozen public baseline takes an exam on
adapter-off decoys, each decoy lands on a confusion-score axis (red blob
size = how strongly the baseline over-fires), and a sampling-weight ramp
above the axis shows that training attention follows difficulty.
Honesty: the loop is open (decoys scored once) and the phase is reported
as a controlled ablation excluded from the final model.
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).parent
INK = "#0f172a"
MUTED = "#64748b"
SLATE = ("#f8fafc", "#475569")
BLUE = ("#eff6ff", "#1d4ed8")
PINK = ("#fce7f3", "#9d174d")
TAN = "#e7d6b6"


def box(ax, cx, cy, w, h, t, *, fc=SLATE[0], ec=SLATE[1], fs=8.5, bold=False, lw=1.3):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=1.0",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(cx, cy, t, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", color=INK, zorder=3)


def arr(ax, p1, p2, *, c="#475569", lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13,
                                 connectionstyle=f"arc3,rad={rad}",
                                 color=c, lw=lw, shrinkA=2, shrinkB=2, zorder=4))


def decoy(ax, cx, cy, half, blob):
    """A tan decoy tile; red blob size encodes how strongly the baseline fires."""
    ax.add_patch(Rectangle((cx - half, cy - half), 2 * half, 2 * half,
                           fc=TAN, ec="#8a6d3b", lw=1.2, zorder=3))
    if blob > 0:
        ax.add_patch(Ellipse((cx, cy), blob * half, blob * half * 0.8,
                             fc="#ef4444", ec="#b91c1c", alpha=0.6, lw=1.0, zorder=4))


def main():
    fig, ax = plt.subplots(figsize=(8.2, 6.6), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(17.4, 92)
    ax.axis("off")

    ax.text(50, 88.6, "Synthetic hard-negative mining",
            ha="center", fontsize=14, weight="bold", color=INK)
    ax.text(50, 84.4, "decoys are scored by how strongly the frozen baseline "
            "over-fires; training weight follows the score",
            ha="center", fontsize=8.8, style="italic", color="#475569")

    # ---- row 1: decoy generation ----------------------------------------
    box(ax, 24, 75, 40, 10,
        "Decoy generator\nbase SDXL, DreamBooth adapter off,\n"
        "confusable-category prompts",
        fc=BLUE[0], ec=BLUE[1], fs=8.2)
    ax.text(73, 81.6, "decoy pool", ha="center", fontsize=8.4,
            weight="bold", color=INK)
    for cx, b in zip([58, 68, 78, 88], [0.9, 0.3, 1.5, 0.15]):
        decoy(ax, cx, 75, 4, b)
    ax.text(73, 66.6, "curated confusable categories, e.g.: puddles,\n"
            "hoof prints, mounds, mud polygons, algal mats, glare",
            ha="center", fontsize=7.2, color=MUTED)
    arr(ax, (44.4, 75), (53.5, 75))
    arr(ax, (73, 63.8), (70, 61.2), rad=-0.05, c="#94a3b8")

    # ---- row 2: the exam (confusion-score axis + weight ramp) ------------
    ax.text(50, 60.2, "SCORED BY THE FROZEN PUBLIC BASELINE",
            ha="center", fontsize=7.6, weight="bold", color=MUTED)

    # weight ramp (sampling attention grows with c)
    ax.add_patch(Polygon([(14, 48.6), (90, 48.6), (90, 55.2)],
                         closed=True, fc="#fbcfe8", ec="#9d174d",
                         lw=1.0, alpha=0.55, zorder=1))
    ax.text(74.5, 56.4, "sampling weight $\\propto c$", ha="center",
            fontsize=8.4, weight="bold", style="italic", color="#9d174d", zorder=5)

    # the axis with decoys sorted easy -> hard
    ax.add_patch(FancyArrowPatch((12, 38.8), (93, 38.8), arrowstyle="-|>",
                                 mutation_scale=13, color=SLATE[1], lw=1.4, zorder=2))
    for cx, b, cl in zip([20, 41, 62, 84], [0.15, 0.6, 1.1, 1.7],
                         ["$c \\approx 0$", "$c \\approx 0.2$",
                          "$c \\approx 0.5$", "$c \\approx 0.9$"]):
        decoy(ax, cx, 43.4, 4, b)
        ax.plot([cx, cx], [38.2, 39.4], c=SLATE[1], lw=1.2, zorder=3)
        ax.text(cx, 36.3, cl, ha="center", fontsize=7.4, color="#334155")
    ax.text(13, 36.3, "easy", ha="center", fontsize=7.4, style="italic", color=MUTED)
    ax.text(92.5, 36.3, "hard", ha="center", fontsize=7.4, style="italic", color="#9d174d")
    ax.text(50, 31.8, "confusion score   $c=\\frac{1}{HW}\\sum_{ij}"
            "\\mathbf{1}\\,[\\,\\hat p_{ij}\\geq 0.5\\,]$",
            ha="center", fontsize=10.5, color=INK)

    # ---- row 3: negative phase ------------------------------------------
    arr(ax, (50, 29.0), (50, 26.6))
    box(ax, 50, 22.2, 88, 8,
        "Negative phase:  sample decoys $\\propto c$,  train against all-zeros masks\n"
        "open loop, scored once; ablation only, excluded from the final model",
        fc=PINK[0], ec=PINK[1], fs=8.2, bold=True)

    fig.savefig(HERE / "hardneg_mining.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(HERE / "hardneg_mining.png", bbox_inches="tight", pad_inches=0.06, dpi=200)
    print("wrote hardneg_mining.pdf / .png")


if __name__ == "__main__":
    main()
