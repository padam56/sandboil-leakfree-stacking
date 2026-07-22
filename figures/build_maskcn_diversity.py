"""Paper 2 (Data-sources subsection): MaskCN diversity gallery.

A 3x6 grid of MaskCN singles spanning distinct source masks, boil sizes,
scene framings and lighting -- evidence that MaskCN is a DIVERSITY engine:
one mask bank + prompt variety yields many distinct, labelled boils.

No IoU claim; this is a labeling / diversity figure only.
"""
from __future__ import annotations
import glob, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT/"data/preset_eval_30step/maskcn_new"
HERE = Path(__file__).parent
SZ = 300
NROW, NCOL = 3, 6

def thumb(p):
    return np.asarray(Image.open(p).convert("RGB").resize((SZ, SZ)))/255.0

def cov(p):
    return (np.asarray(Image.open(p).convert("L")) > 127).mean()

def pick(n):
    """One image per distinct source mask, ordered by coverage so the grid
    reads small->large boils; pick evenly across the coverage range and across
    seeds so neighbouring tiles are not near-duplicates."""
    masks = sorted(glob.glob(str(NEW/"masks/*.png")))
    by_src = {}
    for m in masks:
        src = os.path.basename(m).split("_p")[0]
        # only keep masks whose paired image actually exists, so every picked
        # source yields a real tile (no blank cells in the grid)
        stem = os.path.splitext(os.path.basename(m))[0]
        if (NEW/"images"/f"{stem}.png").exists():
            by_src.setdefault(src, []).append(m)
    reps = []
    for k, (src, ms) in enumerate(sorted(by_src.items())):
        ms = sorted(ms)
        # vary the seed index per source so lighting/framing differs tile-to-tile
        rep = ms[(k*5) % len(ms)]
        reps.append((src, rep, cov(rep)))
    reps.sort(key=lambda r: r[2])
    if len(reps) >= n:
        idx = np.linspace(0, len(reps)-1, n).astype(int)
        reps = [reps[i] for i in idx]
    out = []
    for src, mp, c in reps[:n]:
        stem = os.path.splitext(os.path.basename(mp))[0]
        ip = NEW/"images"/f"{stem}.png"
        if ip.exists():
            out.append((src, ip, c))
    return out

def main():
    cols = pick(NROW*NCOL)
    fig, ax = plt.subplots(NROW, NCOL, figsize=(2.0*NCOL, 2.0*NROW), dpi=170)
    ax = ax.ravel()
    for k, (src, ip, c) in enumerate(cols):
        ax[k].imshow(thumb(ip))
        # no per-tile title: the raw dataset source id is internal jargon and
        # the figure's point is diversity, not per-tile identity
        ax[k].set_xticks([]); ax[k].set_yticks([])
    for k in range(len(cols), len(ax)):
        ax[k].axis("off")
    fig.suptitle("MaskCN diversity: distinct labelled boils from one mask bank "
                 "(varied size, scene and lighting)",
                 fontsize=11, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(HERE/"maskcn_diversity.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(HERE/"maskcn_diversity.png", bbox_inches="tight", pad_inches=0.05, dpi=170)
    print(f"wrote maskcn_diversity ({len(cols)} tiles)")
    for src, ip, c in cols:
        print(f"  {src:12s} cov={c:.3f} {ip.name}")

if __name__ == "__main__":
    main()
