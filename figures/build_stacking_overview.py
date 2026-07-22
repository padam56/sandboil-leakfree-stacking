"""Centerpiece methodology figure for Paper 2: leak-free 5-fold cross-validated
stacking with per-architecture temperature calibration.

Redesign notes (v2):
  * one clean left-to-right spine: data -> filter -> learners -> OOF cube
    -> calibration -> meta-learner -> stacked mask (output ends the row)
  * the out-of-fold cube is drawn as an isometric 5-layer stack, not a text box
  * a fold-strip glyph (4 train cells + 1 amber held-out cell) visualises K=5
  * the two novelties carry amber chip badges ("novelty 1/2") and thicker rules
  * hard-negative phase is a full-width bottom band feeding the learner group
  * calibration shows the correct logit scaling sigma(z_a/T_a)
  * no internal repo names (source-tagged synthetic pool, not augmented_mix2)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).parent
OUT_PDF = HERE / "stacking_overview.pdf"
OUT_PNG = HERE / "stacking_overview.png"

INK = "#0f172a"
MUTED = "#64748b"
SLATE = ("#f8fafc", "#475569")
BLUE = ("#eff6ff", "#1d4ed8")
CYAN = ("#ecfeff", "#0e7490")
AMBER = ("#fef3c7", "#b45309")     # reserved for the two novelties
VIOLET = ("#f5f3ff", "#6d28d9")
GREEN = ("#dcfce7", "#15803d")
PINK = ("#fdf2f8", "#9d174d")


def box(ax, cx, cy, w, h, text, *, fc=SLATE[0], ec=SLATE[1], fs=9.5,
        bold=False, lw=1.2, tc=INK):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=1.3",
        fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", color=tc, zorder=3)


def badge(ax, cx, cy, text):
    """Amber chip badge marking a methodological novelty."""
    w = 1.8 + 1.12 * len(text)
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - 1.6), w, 3.2,
        boxstyle="round,pad=0.02,rounding_size=1.6",
        fc=AMBER[1], ec=AMBER[1], lw=0, zorder=4))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.6,
            weight="bold", color="white", zorder=5)


def arrow(ax, p1, p2, *, color="#475569", lw=1.2, rad=0.0, ms=11):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=ms,
        connectionstyle=f"arc3,rad={rad}",
        color=color, lw=lw, shrinkA=2, shrinkB=2, zorder=1))


def stage_label(ax, cx, cy, text):
    ax.text(cx, cy, text.upper(), ha="center", va="center", fontsize=8.2,
            weight="bold", color=MUTED)


def fold_strip(ax, cx, cy, cell=2.5, gap=0.45):
    """K=5 fold glyph: four train cells + one amber held-out cell."""
    x0 = cx - (5 * cell + 4 * gap) / 2
    for i in range(5):
        held = (i == 3)
        ax.add_patch(Rectangle(
            (x0 + i * (cell + gap), cy - cell / 2), cell, cell,
            fc=("#64748b" if held else "#e2e8f0"),   # held-out: neutral slate
            ec=("#334155" if held else SLATE[1]),     # (amber reserved for novelties)
            lw=1.4 if held else 0.9, zorder=3))
    ax.text(cx - 1.5, cy - cell / 2 - 2.0, "train folds", ha="center", va="center",
            fontsize=7.4, color=MUTED)
    ax.text(x0 + 3 * (cell + gap) + cell / 2, cy + cell / 2 + 1.8, "held-out",
            ha="center", va="center", fontsize=7.4, color="#334155", weight="bold")


def oof_cube(ax, cx, cy, w=10.5, h=13.5, dx=1.05, dy=0.85, n=5):
    """Isometric stack of n probability layers."""
    for i in range(n - 1, -1, -1):
        ox, oy = cx + (i - (n - 1) / 2) * dx, cy + (i - (n - 1) / 2) * dy
        front = (i == 0)
        ax.add_patch(FancyBboxPatch(
            (ox - w / 2, oy - h / 2), w, h,
            boxstyle="round,pad=0.02,rounding_size=1.0",
            fc=(CYAN[0] if front else "#d9f4f8"), ec=CYAN[1],
            lw=1.3 if front else 0.8,
            alpha=1.0 if front else 0.85, zorder=2 + (n - i)))
    ax.text(cx - (n - 1) / 2 * dx, cy - (n - 1) / 2 * dy,
            "out-of-fold\nprobabilities", ha="center", va="center",
            fontsize=8.6, color=INK, zorder=9)


def main():
    fig, ax = plt.subplots(figsize=(16.0, 6.4), dpi=200)
    ax.set_xlim(0, 122)
    ax.set_ylim(0, 57)
    ax.axis("off")

    ax.text(61, 55.2, "Leak-free 5-fold cross-validated stacking with "
            "per-architecture temperature calibration",
            ha="center", va="center", fontsize=13.0, weight="bold", color=INK)

    SPINE = 33.5          # y of the main pipeline axis

    # ---- stage 1: data ----------------------------------------------------
    stage_label(ax, 9, 50.9, "data")
    box(ax, 9, 42.5, 15, 8, "Real train set\n204 images + masks",
        fc=BLUE[0], ec=BLUE[1], fs=9.3)
    box(ax, 9, 31, 15, 9.5, "Synthetic pool\n(each tagged to its\nreal parent image)",
        fc=BLUE[0], ec=BLUE[1], fs=8.8)

    # ---- stage 2: leak-free filter (novelty 1) ---------------------------
    fx = 28.5
    stage_label(ax, fx, 50.9, "leak-free filter")
    box(ax, fx, 36.5, 16.5, 17.5,
        "Per-fold synthetic filter\n\nsynth admitted to fold $f$\n"
        "only if its real parent\nis in fold $f$'s train split",
        fc=AMBER[0], ec=AMBER[1], fs=8.8, lw=1.8)
    badge(ax, fx, 45.25, "novelty 1")
    fold_strip(ax, fx, 22.5)
    arrow(ax, (16.8, 42.5), (20.0, 39.5))
    arrow(ax, (16.8, 31), (20.0, 34))

    # ---- stage 3: base learners ------------------------------------------
    bx, bw, bh = 55, 29, 4.6
    ys = [47.5, 41.2, 34.9, 28.6, 22.3]
    ax.text(bx, 50.9, "5 BASE LEARNERS  ×  5-FOLD CV", ha="center",
            fontsize=8.2, weight="bold", color=MUTED)
    learners = [
        ("SandBoilNet  (ConvNeXt-S + scSE)", True),
        ("Transformer  (SegFormer / MiT-B2)", False),
        ("Pyramid  (FPN / ConvNeXt-S)", False),
        ("Nested CNN  (U-Net++ / EffNet-B4)", False),
        ("Atrous  (DeepLabV3+ / EffNet-B4)", False),
    ]
    for (txt, hl), yy in zip(learners, ys):
        box(ax, bx, yy, bw, bh, txt, fc=("#e2e8f0" if hl else SLATE[0]),
            ec=SLATE[1], fs=8.2, bold=hl, lw=1.6 if hl else 1.0)
        arrow(ax, (fx + 8.5, min(max(yy, 30.5), 42.5)), (bx - bw / 2 - 0.4, yy),
              color="#94a3b8", lw=0.9, rad=0.06 if yy != SPINE else 0.0)

    # ---- stage 4: out-of-fold cube ---------------------------------------
    ox = 79.5
    # the 5 offset layers make the stack wider than w
    CUBE_L, CUBE_R = ox - 7.35, ox + 7.35
    stage_label(ax, ox, 50.9, "oof cube")
    oof_cube(ax, ox, SPINE + 1.5)
    for yy in ys:
        # stop clear of the stack's left face so the arrowhead stays visible
        arrow(ax, (bx + bw / 2 + 0.4, yy), (CUBE_L - 0.7, SPINE + 1.5 + (yy - SPINE) * 0.22),
              color="#94a3b8", lw=0.9, rad=-0.05)

    # ---- stage 5: calibration (novelty 2) --------------------------------
    # spaced off the cube so the connector keeps a visible shaft
    cx = 96.5
    stage_label(ax, cx, 50.9, "calibration")
    box(ax, cx, 35, 12.5, 12.5,
        "Per-architecture\ntemperature\n$\\sigma(z_a\\,/\\,T_a)$",
        fc=AMBER[0], ec=AMBER[1], fs=9.3, lw=1.8)
    # centred on its box to clear the cube
    badge(ax, cx, 41.25, "novelty 2")
    arrow(ax, (CUBE_R + 0.4, SPINE + 1.5), (cx - 6.5, 35))

    # ---- stage 6: meta-learner + output ----------------------------------
    mx = 112.5   # shifted with the calibration box to keep the spacing even
    stage_label(ax, mx, 50.9, "stacking")
    box(ax, mx, 35, 14, 10,
        "Per-pixel\nlogistic-regression\nmeta-learner", fc=VIOLET[0],
        ec=VIOLET[1], fs=9.0)
    box(ax, mx, 22.5, 13.5, 7.5, "Stacked mask", fc=GREEN[0], ec=GREEN[1],
        fs=10.5, bold=True)
    arrow(ax, (cx + 6.5, 35), (mx - 7.2, 35))
    arrow(ax, (mx, 29.8), (mx, 26.5), color=GREEN[1], lw=1.5)

    # ---- hard-negative band (bottom, full width under the spine) ---------
    hx, hw = 47.5, 79
    box(ax, hx, 9.5, hw, 8.5,
        "Hard-negative phase:  defect-disabled synthetic negatives, "
        "confusion-scored by the public baseline,\nweighted by score $c$; "
        "evaluated as a controlled ablation and excluded from the final model",
        fc=PINK[0], ec=PINK[1], fs=8.8)
    # stop just above the band's top edge
    arrow(ax, (9, 26.2), (9, 14.2), color=PINK[1], lw=1.1)
    # right-aligned so the second line clears the arrow shaft
    ax.text(7.9, 20.2, "same\ngenerator", ha="right", va="center", fontsize=7.4,
            linespacing=1.35, style="italic", color=PINK[1])
    arrow(ax, (55, 14.2), (55, 19.8), color=PINK[1], lw=1.3)
    ax.text(57.2, 16.9, "augments training", ha="left", va="center", fontsize=7.6,
            style="italic", color=PINK[1])

    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.06, dpi=200)
    print(f"wrote {OUT_PDF.name} and {OUT_PNG.name}")


if __name__ == "__main__":
    main()
