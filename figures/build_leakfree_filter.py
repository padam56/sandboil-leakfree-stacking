"""Paper 2 schematic, v10: the leak-free per-fold filter as a constraint
on the fold boundary.

Top strip: a REAL parent and its REAL synthetic descendants (concrete
anchor for the family concept). Bottom: two partition panels; families
are node-and-edge trees, and the invariant is visible: in the naive
split three lineage edges cross the fold boundary (the leak), in the
leak-free split those descendants are ejected while the family whose
parent stays in training keeps its synthetic images.

Full clean layout: every label position derived with explicit
clearances; no element may touch a border, line, or another label.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = Path(__file__).parent
ROOT = Path(__file__).resolve().parents[1]
AUG = ROOT / "data/augmented_mix2"
RED = ("#fee2e2", "#b91c1c")
GREEN = ("#dcfce7", "#15803d")
SLATE = ("#f1f5f9", "#334155")
AMBER = ("#fef3c7", "#b45309")
BLUE = ("#dbeafe", "#1d4ed8")
MUTED = "#64748b"


def find_family():
    rows = [json.loads(l) for l in open(AUG / "manifest.jsonl") if l.strip()]
    from collections import Counter
    cnt = Counter(r["source"] for r in rows)
    for src, n in cnt.most_common():
        p = ROOT / f"data/best_sandboils/images/{src}.jpg"
        if n >= 3 and p.exists():
            kids = [AUG / r["image"] for r in rows if r["source"] == src][:3]
            return src, p, kids
    raise RuntimeError("no suitable family")


def thumb(path, s=256):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)).resize((s, s))
    return np.asarray(im)


def place(ax, img, cx, cy, half, ec="#334155", lw=1.4):
    ax.imshow(img, extent=[cx - half, cx + half, cy - half, cy + half], zorder=3, aspect="auto")
    ax.add_patch(plt.Rectangle((cx - half, cy - half), 2 * half, 2 * half,
                               fill=False, ec=ec, lw=lw, zorder=4))


def box(ax, cx, cy, w, h, t, *, fc=SLATE[0], ec=SLATE[1], fs=8.5, bold=False, lw=1.3):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=1.0",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(cx, cy, t, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", color="#0f172a", zorder=3)


def main():
    src, parent, kids = find_family()
    tag = src
    fig, ax = plt.subplots(figsize=(8.4, 7.6), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(12.2, 100)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- title + badge + subtitle ---------------------------------------
    ax.text(50, 97.2, "Leak-free per-fold synthetic filter",
            ha="center", fontsize=14, weight="bold")
    ax.add_patch(FancyBboxPatch((4.5, 95.6), 13.6, 3.4,
                                boxstyle="round,pad=0.02,rounding_size=1.7",
                                fc=AMBER[1], ec=AMBER[1], lw=0, zorder=4))
    ax.text(11.3, 97.3, "novelty 1", ha="center", va="center", fontsize=7.8,
            weight="bold", color="white", zorder=5)
    ax.text(50, 92.6, "a synthetic image may train a fold only if its real "
            "parent is in that fold's training split",
            ha="center", fontsize=9.2, style="italic", color="#475569")

    # ---- family strip (REAL photos) --------------------------------------
    ax.text(13, 89.6, r"Real parent $x_k$", ha="center", fontsize=8.8, weight="bold")
    ax.text(61, 89.6, "3 synthetic descendants", ha="center", fontsize=8.8, weight="bold")
    ax.text(61, 87.3, f"source_image_id = {tag}", ha="center", fontsize=7.6, color=BLUE[1])
    place(ax, thumb(parent), 13, 78.2, 8.3, ec=BLUE[1], lw=2.2)
    for i, (k, cx) in enumerate(zip(kids, [45, 61, 77])):
        place(ax, thumb(k), cx, 78.2, 6.9, ec=BLUE[1], lw=1.5)
        ax.text(cx, 68.6, rf"$s_{i + 1}$", ha="center", fontsize=8.4, color=BLUE[1])
    ax.text(13, 67.6, f"{tag}", ha="center", fontsize=8.4, color="#475569")
    ax.add_patch(FancyArrowPatch((21.6, 78.2), (37.6, 78.2), arrowstyle="-|>",
                                 mutation_scale=13, color=BLUE[1], lw=1.4, zorder=4))
    ax.text(29.5, 80.6, "generate", ha="center", fontsize=7.8,
            style="italic", color=BLUE[1])

    # ---- divider + scenario pill -----------------------------------------
    ax.plot([2, 98], [63.6, 63.6], ls=":", lw=1.0, color="#94a3b8")
    box(ax, 50, 63.6, 52, 4.0,
        r"in fold $f$ the parent is held out:   $\mathcal{V}_f = \{x_k\}$",
        fc="#f1f5f9", ec="#94a3b8", fs=8.6)

    # ---- partition panels -------------------------------------------------
    def parent_node(cx, cy, label):
        ax.add_patch(Circle((cx, cy), 2.8, fc=BLUE[0], ec=BLUE[1], lw=1.5, zorder=4))
        ax.text(cx, cy, label, ha="center", va="center", fontsize=7.6,
                color="#0f172a", zorder=5)

    def synth_node(cx, cy, label, *, ghost=False, half=2.4):
        ax.add_patch(plt.Rectangle((cx - half, cy - half), 2 * half, 2 * half,
                                   fc=("none" if ghost else "#dbeafe"),
                                   ec=("#94a3b8" if ghost else BLUE[1]),
                                   lw=1.1, ls=("--" if ghost else "-"), zorder=4))
        if not ghost:
            ax.text(cx, cy, label, ha="center", va="center", fontsize=7.0,
                    color="#0f172a", zorder=5)

    def edge(p1, p2, *, leak=False):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-",
                                     color=(RED[1] if leak else "#94a3b8"),
                                     lw=1.5 if leak else 1.1,
                                     ls=("--" if leak else "-"),
                                     shrinkA=1, shrinkB=1, zorder=3))

    P_TOP, P_BOT = 56.2, 21.4

    def panel(cx, naive):
        ax.add_patch(FancyBboxPatch((cx - 22, P_BOT), 44, P_TOP - P_BOT,
                                    boxstyle="round,pad=0.02,rounding_size=1.4",
                                    fc="#ffffff",
                                    ec=("#fca5a5" if naive else "#86efac"),
                                    lw=1.3, zorder=1))
        bx = cx + 8
        ax.plot([bx, bx], [P_BOT + 1.2, P_TOP - 1.2], c="#475569", lw=2.2, zorder=2)
        ax.text(bx + 1.2, P_BOT + 2.0, "fold boundary", rotation=90,
                ha="left", va="bottom", fontsize=6.9, color=MUTED, zorder=3)
        ax.text(cx - 7, P_TOP - 2.4, "TRAIN POOL", ha="center", fontsize=7.4,
                weight="bold", color=MUTED, zorder=3)
        ax.text(cx + 15.5, P_TOP - 2.4, "VAL", ha="center", fontsize=7.4,
                weight="bold", color=MUTED, zorder=3)

        # held-out parent in the validation zone
        parent_node(cx + 15.5, 40.5, r"$x_k$")

        # family whose parent stays in training keeps its synth
        parent_node(cx - 14, 48.0, r"$x_m$")
        edge((cx - 15.6, 45.7), (cx - 18.3, 41.0))
        edge((cx - 12.4, 45.7), (cx - 9.7, 41.0))
        synth_node(cx - 18.5, 38.6, r"$t_1$")
        synth_node(cx - 9.5, 38.6, r"$t_2$")

        sx = cx + 2
        s_ys = [50.0, 42.5, 35.0]
        if naive:
            for yy, lab in zip(s_ys, ("$s_1$", "$s_2$", "$s_3$")):
                synth_node(sx, yy, lab)
                edge((sx + 2.4, yy), (cx + 12.6, 40.5), leak=True)
            ax.text(bx + 2.6, 51.0, "leak", ha="left", fontsize=8.0,
                    weight="bold", color=RED[1], zorder=5)
            ax.text(cx, 16.4, "3 lineage edges cross the boundary:\n"
                    "optimistic validation",
                    ha="center", fontsize=7.8, style="italic", color=RED[1])
        else:
            for yy in s_ys:
                synth_node(sx, yy, "", ghost=True)
            ax.add_patch(FancyArrowPatch((sx, 32.3), (cx - 3, 29.0),
                                         arrowstyle="-|>", mutation_scale=11,
                                         color=AMBER[1], lw=1.5, zorder=5))
            ax.text(sx - 3.4, 35.0, "ejected", ha="right", fontsize=7.4,
                    style="italic", weight="bold", color=AMBER[1], zorder=5)
            ax.add_patch(FancyBboxPatch((cx - 15.5, 24.4), 19, 4.6,
                                        boxstyle="round,pad=0.02,rounding_size=1.0",
                                        fc="#f8fafc", ec="#94a3b8", lw=1.0, zorder=3))
            for xx in (cx - 12, cx - 6, cx):
                ax.add_patch(plt.Rectangle((xx - 1.7, 25.0), 3.4, 3.4,
                                           fc="#dbeafe", ec=RED[1], lw=1.0, zorder=4))
                ax.text(xx, 26.7, "✗", ha="center", va="center", fontsize=8.5,
                        weight="bold", color=RED[1], zorder=6)
            ax.text(cx - 14, 32.6, "kept: parent\n$x_m$ in train", ha="center",
                    fontsize=7.0, color=GREEN[1], zorder=4)
            ax.text(cx, 16.4, "no lineage edge crosses the boundary:\n"
                    "validation is informationally independent",
                    ha="center", fontsize=7.8, style="italic", color=GREEN[1])

    ax.text(25, 58.8, "NAIVE  (leaky)", ha="center", fontsize=10.6,
            weight="bold", color=RED[1])
    ax.text(75, 58.8, "LEAK-FREE  (ours)", ha="center", fontsize=10.6,
            weight="bold", color=GREEN[1])
    panel(25, naive=True)
    panel(75, naive=False)

    fig.savefig(HERE / "leakfree_filter.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(HERE / "leakfree_filter.png", bbox_inches="tight", pad_inches=0.06, dpi=200)
    print(f"wrote leakfree_filter.pdf / .png  (family={src}, {len(kids)} kids)")


if __name__ == "__main__":
    main()
