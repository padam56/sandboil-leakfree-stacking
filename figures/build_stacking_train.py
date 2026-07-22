"""Paper 2, Figure (train phase), v2: five-fold CV stacking training.

Redesign notes:
  * the five identical fold cards are replaced by a fold-rotation matrix
    (K=5 rows; the amber cell marches down the diagonal = held-out fold),
    the canonical CV picture
  * the five-architecture container (which duplicated Figure 5) collapses
    to one box referencing Figure 5
  * shares Figure 1's visual language: amber + chip badges for the two
    novelties, isometric cyan OOF stack, violet meta-learner
  * narrower canvas so fonts render larger at \\columnwidth
  * no em-dashes, no repo paths
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).parent
INK = "#0f172a"
MUTED = "#64748b"
SLATE = ("#f8fafc", "#475569")
BLUE = ("#eff6ff", "#1d4ed8")
CYAN = ("#ecfeff", "#0e7490")
AMBER = ("#fef3c7", "#b45309")
VIOLET = ("#f5f3ff", "#6d28d9")


def box(ax, cx, cy, w, h, t, *, fc=SLATE[0], ec=SLATE[1], fs=8.6, bold=False, lw=1.2):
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


def oof_stack(ax, cx, cy, w=34, h=11, dx=1.2, dy=1.0, n=5):
    for i in range(n - 1, -1, -1):
        ox, oy = cx + (i - (n - 1) / 2) * dx, cy + (i - (n - 1) / 2) * dy
        front = (i == 0)
        ax.add_patch(FancyBboxPatch((ox - w / 2, oy - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=1.0",
                                    fc=(CYAN[0] if front else "#d9f4f8"),
                                    ec=CYAN[1], lw=1.3 if front else 0.8,
                                    zorder=2 + (n - i)))
    ax.text(cx - (n - 1) / 2 * dx, cy - (n - 1) / 2 * dy,
            "Out-of-fold prediction cube\n(204 × 512 × 512 × 5)",
            ha="center", va="center", fontsize=8.0, weight="bold",
            color=INK, zorder=9)


def main():
    fig, ax = plt.subplots(figsize=(7.2, 10.2), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141)
    ax.axis("off")

    ax.text(50, 138, "Training phase: five-fold cross-validated stacking",
            ha="center", fontsize=12.6, weight="bold", color=INK)

    # ---- data ------------------------------------------------------------
    box(ax, 26, 128.5, 44, 10, "Real train set\n204 images + masks\n(512×512)",
        fc=BLUE[0], ec=BLUE[1], fs=8.4, bold=True)
    box(ax, 75, 128.5, 44, 10, "Synthetic pool\nsource-tagged to its\nreal parent image",
        fc=BLUE[0], ec=BLUE[1], fs=8.4)

    # ---- split + filter --------------------------------------------------
    box(ax, 26, 113.5, 44, 8, "K-fold split on the\nREAL images only  (K = 5)",
        fc=SLATE[0], ec=SLATE[1], fs=8.4)
    box(ax, 75, 113.5, 44, 9.5,
        "Per-fold leak-free filter\nkeep a synthetic image only if its\nparent is in that fold's train split",
        fc=AMBER[0], ec=AMBER[1], fs=8.0, lw=1.8)
    badge(ax, 56, 118.25, "novelty 1")
    arr(ax, (26, 123.3), (26, 117.8))
    arr(ax, (75, 123.3), (75, 118.5))

    # ---- fold rotation matrix -------------------------------------------
    ax.text(50, 106.3, "FOLD ROTATION  (K = 5)",
            ha="center", fontsize=7.6, weight="bold", color=MUTED)
    cell_w, cell_h, gap = 9.2, 4.6, 1.1
    x0 = 34
    rows_y = [100.8 - r * (cell_h + gap) for r in range(5)]
    for r, ry in enumerate(rows_y):
        ax.text(x0 - 3.5, ry, f"Fold {r}", ha="right", va="center",
                fontsize=7.8, color=INK)
        for c in range(5):
            held = (c == r)
            ax.add_patch(Rectangle(
                (x0 + c * (cell_w + gap), ry - cell_h / 2), cell_w, cell_h,
                fc=("#64748b" if held else "#e2e8f0"),   # held-out: neutral slate
                ec=("#334155" if held else SLATE[1]),     # (amber reserved for novelties)
                lw=1.5 if held else 0.8, zorder=3))
    ly = rows_y[-1] - 6.4
    ax.add_patch(Rectangle((21, ly - 1.5), 3.4, 3, fc="#e2e8f0", ec=SLATE[1], lw=0.8))
    # narrow lines kept left of the central x=50 connector arrow
    ax.text(25.6, ly, "train: 163 real\n+ filtered synth\n(augmented)",
            ha="left", va="center", fontsize=6.8, color="#334155")
    ax.add_patch(Rectangle((53, ly - 1.5), 3.4, 3, fc="#64748b", ec="#334155", lw=1.3))
    ax.text(57.6, ly, "held-out val: 41 real\n(no synth, no augmentation)",
            ha="left", va="center", fontsize=7.2, color="#334155")
    arr(ax, (26, 109.4), (34.5, 103.8), rad=0.10, c="#94a3b8", lw=1.0)
    arr(ax, (75, 108.6), (67, 103.8), rad=-0.10, c="#94a3b8", lw=1.0)

    # ---- per-fold training ----------------------------------------------
    ty = 56.5
    box(ax, 50, ty, 84, 9,
        "Each fold trains the five base learners of Figure 5\n"
        "5 architectures × 5 folds = 25 models, fixed deterministic seed cascade",
        fc=SLATE[0], ec=SLATE[1], fs=8.2, bold=True)
    arr(ax, (50, rows_y[-1] - 3.0), (50, ty + 4.8))

    # ---- OOF cube --------------------------------------------------------
    oy = 38
    oof_stack(ax, 50, oy)
    arr(ax, (50, ty - 4.8), (50, oy + 6.8))
    ax.text(85.5, oy, "leak-free:\nevery train image\nis predicted only by\na model that never\nsaw it",
            ha="center", va="center", fontsize=7.2, style="italic", color=CYAN[1])
    ax.text(14.5, oy, "heavy augmentation\nat train time only;\nvalidation never\naugmented",
            ha="center", va="center", fontsize=7.2, style="italic", color=MUTED)

    # ---- calibration (novelty 2) -----------------------------------------
    cy = 21.5
    box(ax, 50, cy, 56, 9,
        "Per-architecture temperature calibration\n$\\sigma(z_a\\,/\\,T_a)$,  one $T_a$ per backbone",
        fc=AMBER[0], ec=AMBER[1], fs=8.4, lw=1.8)
    badge(ax, 31.5, 26.0, "novelty 2")
    arr(ax, (50, 31.2), (50, 26.2))

    # ---- meta-learner ----------------------------------------------------
    box(ax, 50, 8, 56, 8,
        "Per-pixel meta-learner fitted on the OOF cube\nlogistic regression (adopted): 5 weights + bias",
        fc=VIOLET[0], ec=VIOLET[1], fs=8.4, bold=True)
    arr(ax, (50, 17.0), (50, 12.2))

    fig.savefig(HERE / "stacking_train.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(HERE / "stacking_train.png", bbox_inches="tight", pad_inches=0.06, dpi=200)
    print("wrote stacking_train.pdf / .png")


if __name__ == "__main__":
    main()
