"""Paper 2 schematic: the five complementary backbone families (v2).

Each row: family chip (name + locked base learner), a family-tinted
structure icon, the inductive bias it contributes, and the held-out
architecture-search IoU (Table I). The champion row (SandBoilNet,
ConvNeXt-S + scSE) is highlighted to match Figure 1. Amber is reserved
across figures for the two methodological novelties, so no family uses it.
No em-dashes anywhere (author style rule).
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

HERE = Path(__file__).parent
INK = "#0f172a"
MUTED = "#64748b"

# family palette: slate / violet / teal / green / blue  (amber reserved for novelties)
FAMS = [("#e2e8f0", "#334155"), ("#ede9fe", "#6d28d9"), ("#ccfbf1", "#0f766e"),
        ("#dcfce7", "#15803d"), ("#dbeafe", "#1d4ed8")]


def glyph(ax, kind, cx, cy, fc, ec):
    if kind == "unet":
        ax.plot([cx - 3.2, cx - 3.2, cx + 3.2, cx + 3.2],
                [cy + 3, cy - 3, cy - 3, cy + 3], c=ec, lw=1.7, zorder=4)
        for x in (cx - 3.2, cx + 3.2):
            ax.add_patch(Circle((x, cy + 3), 0.75, fc=fc, ec=ec, lw=1.1, zorder=5))
    elif kind == "transformer":
        for dy in (3, 0, -3):
            ax.add_patch(Rectangle((cx - 3.4, cy + dy - 1.0), 6.8, 2.0,
                                   fc=fc, ec=ec, lw=1.1, zorder=4))
        ax.text(cx, cy - 0.1, "$\\ast$", ha="center", va="center",
                fontsize=9, color=ec, zorder=6)
    elif kind == "pyramid":
        for i, w in enumerate((6.4, 4.4, 2.4)):
            ax.add_patch(Rectangle((cx - w / 2, cy - 3 + i * 2.2), w, 1.7,
                                   fc=fc, ec=ec, lw=1.1, zorder=4))
    elif kind == "nested":
        for s in (3.4, 2.2, 1.1):
            ax.add_patch(Rectangle((cx - s, cy - s), 2 * s, 2 * s,
                                   fill=False, ec=ec, lw=1.3, zorder=4))
        ax.add_patch(Rectangle((cx - 3.4, cy - 3.4), 6.8, 6.8,
                               fc=fc, ec="none", zorder=3))
    elif kind == "atrous":
        for ix in (-3, 0, 3):
            for iy in (-3, 0, 3):
                ax.add_patch(Circle((cx + ix, cy + iy), 0.6,
                                    fc=ec, ec="none", zorder=4))


def main():
    rows = [
        ("unet", "SandBoilNet", "ConvNeXt-S + scSE",
         "channel & spatial gating on skips;\nsharpens the boil rim", "0.647", True),
        ("transformer", "Transformer", "SegFormer / MiT-B2",
         "hierarchical self-attention;\nlong-range global context", "0.621", False),
        ("pyramid", "Pyramid", "FPN / ConvNeXt-S",
         "multi-scale feature pyramid;\nscale invariance", "0.658", False),
        ("atrous", "Atrous", "DeepLabV3+ / EffNet-B4",
         "dilated ASPP;\nwide receptive field", "0.628", False),
        ("nested", "Nested CNN", "U-Net++ / EffNet-B4",
         "dense nested skip pathways;\nfine boundary recovery", "0.621", False),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 5.7), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(8.6, 82)
    ax.axis("off")

    ax.text(50, 78.6, "Five complementary backbone families",
            ha="center", fontsize=14, weight="bold", color=INK)
    ax.text(50, 74.2, "diverse inductive biases make the base learners' errors "
            "partly independent: the precondition for stacking",
            ha="center", fontsize=8.6, style="italic", color="#475569")

    # header row
    ax.text(19, 67.8, "FAMILY / BASE LEARNER", ha="center", fontsize=7.6,
            weight="bold", color=MUTED)
    ax.text(41.5, 67.8, "STRUCTURE", ha="center", fontsize=7.6,
            weight="bold", color=MUTED)
    ax.text(66, 67.8, "INDUCTIVE BIAS", ha="center", fontsize=7.6,
            weight="bold", color=MUTED)
    ax.text(91.5, 67.8, "IoU (3 seeds)", ha="center", fontsize=7.6,
            weight="bold", color=MUTED)

    ys = [58.5, 47.5, 36.5, 25.5, 14.5]
    for (kind, fam, model, bias, iou, champ), y, (fc, ec) in zip(rows, ys, FAMS):
        ax.add_patch(FancyBboxPatch(
            (3, y - 4.7), 94, 9.4,
            boxstyle="round,pad=0.02,rounding_size=1.0",
            fc=("#f1f5f9" if champ else "#ffffff"),
            ec=("#475569" if champ else "#cbd5e1"),
            lw=1.5 if champ else 1.0, zorder=1))
        ax.add_patch(FancyBboxPatch(
            (5, y - 3.6), 28, 7.2,
            boxstyle="round,pad=0.02,rounding_size=1.0",
            fc=fc, ec=ec, lw=1.4, zorder=2))
        ax.text(19, y + 1.3, fam, ha="center", fontsize=8.4, weight="bold",
                color=INK, zorder=3)
        ax.text(19, y - 2.0, model, ha="center", fontsize=7.4,
                color="#334155", zorder=3)
        glyph(ax, kind, 41.5, y, fc, ec)
        ax.text(66, y, bias, ha="center", va="center", fontsize=7.8,
                color=INK, zorder=3)
        ax.text(91.5, y, iou, ha="center", va="center",
                fontsize=9.0 if champ else 8.4,
                weight="bold" if champ else "normal",
                color=INK if champ else "#475569", zorder=3)
        if champ:
            ax.add_patch(FancyBboxPatch(
                (82.0, y + 2.1), 16.4, 2.9,
                boxstyle="round,pad=0.02,rounding_size=1.4",
                fc="#475569", ec="#475569", lw=0, zorder=4))
            ax.text(90.2, y + 3.55, "our backbone", ha="center", va="center",
                    fontsize=6.8, weight="bold", color="white", zorder=5)

    fig.savefig(HERE / "backbone_diversity.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(HERE / "backbone_diversity.png", bbox_inches="tight", pad_inches=0.06, dpi=200)
    print("wrote backbone_diversity.pdf / .png")


if __name__ == "__main__":
    main()
