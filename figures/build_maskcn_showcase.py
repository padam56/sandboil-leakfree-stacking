"""Paper 2 (Data-sources subsection): MaskCN label-by-construction showcase.

MaskCN renders a fresh sand boil INTO a target mask shape with a trained
mask-ControlNet + DreamBooth-LoRA (txt2img), so the conditioning mask IS the
ground-truth label by construction (zero manual annotation, no real parent).

Top row    = generated image (a fresh boil rendered into the mask shape).
Bottom row = the conditioning mask = the label (channel-blended overlay on top
             of the generated image so a reader sees the label aligns exactly).

Singles come from the 41-mask bank (ControlNet scale 1.0; diverse source masks
in data/preset_eval/maskcn_new). Procedural multi-boil fields (random ellipses,
scale 1.3) come from data/preset_eval/maskcn_mixed (proc*).

NO IoU claim: the segmentation-augmentation eval of this pool is ongoing.
"""
from __future__ import annotations
import glob, os, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT/"data/preset_eval_30step/maskcn_new"        # diverse singles + masks
MIXED = ROOT/"data/_removed_maskcn_fields/maskcn_mixed" # procedural fields (proc*) + masks
HERE = Path(__file__).parent
SZ = 384

def thumb(p):
    return np.asarray(Image.open(p).convert("RGB").resize((SZ, SZ)))/255.0

def mbin(p):
    return (np.asarray(Image.open(p).convert("L").resize((SZ, SZ))) > 127)

def overlay(img, m, col=(0.95, 0.10, 0.62)):
    """Channel-blend the mask (label) onto the generated image (magenta).
    Magenta contrasts against both sandy tan boils and any green vegetation,
    so the label reads clearly regardless of the rendered scene."""
    o = img.copy()
    for ch, c in enumerate(col):
        o[..., ch] = np.where(m, 0.58*o[..., ch] + 0.42*c, o[..., ch])
    return np.clip(o, 0, 1)

def cov(p):
    return (np.asarray(Image.open(p).convert("L")) > 127).mean()

def sand_score(ip, mp):
    """How convincingly the masked region reads as a sandy boil (bright, low
    green): high for a clear sand deposit, low for a grassy-faint generation."""
    im = np.asarray(Image.open(ip).convert("RGB")).astype(np.float32) / 255
    m = np.asarray(Image.open(mp).convert("L")) > 127
    if m.sum() < 100:
        return -1.0
    reg = im[m]                                   # masked pixels, N x 3
    lum = reg.mean(-1).mean()                      # brightness (sand is light)
    green = np.maximum(reg[:, 1] - np.maximum(reg[:, 0], reg[:, 2]), 0).mean()
    return float(lum - 2.0 * green)                # bright and not-green

def pick_singles(n=4):
    """One image per distinct source mask, chosen to span a range of mask
    coverages (diverse boil shapes), avoiding near-duplicate shapes."""
    masks = sorted(glob.glob(str(NEW/"masks/*.png")))
    by_src = {}
    for m in masks:
        src = os.path.basename(m).split("_p")[0]
        by_src.setdefault(src, []).append(m)
    # representative (median-seed) mask per source, its coverage, and how
    # convincingly the boil renders (sand_score) so grassy-faint ones are dropped
    reps = []
    for src, ms in by_src.items():
        ms = sorted(ms)
        rep = ms[len(ms)//2]
        stem = os.path.splitext(os.path.basename(rep))[0]
        ip = NEW/"images"/f"{stem}.png"
        if not ip.exists():
            continue
        reps.append((src, rep, cov(rep), sand_score(ip, rep)))
    # restrict to a clearly-boil-like coverage band: drop thin slivers and
    # the mega-blobs that read as full-frame ground rather than a discrete boil
    reps = [r for r in reps if 0.08 <= r[2] <= 0.45] or reps
    # keep only the clearly-sandy boils (drop faint/grassy generations), then
    # pick evenly spaced by coverage -> diverse sizes (small..large)
    reps.sort(key=lambda r: -r[3])
    keep = reps[:max(n, (len(reps) * 2) // 3)]
    keep.sort(key=lambda r: r[2])
    k = len(keep)
    if k <= n:
        idx = list(range(k))
    else:
        idx = sorted(set(int(round(x)) for x in np.linspace(0, k - 1, n)))
        j = 0
        while len(idx) < n and j < k:
            if j not in idx:
                idx.append(j)
            j += 1
        idx = sorted(idx)[:n]
    out = []
    for i in idx:
        src, mp, c, s = keep[i]
        stem = os.path.splitext(os.path.basename(mp))[0]
        ip = NEW/"images"/f"{stem}.png"
        if ip.exists():
            out.append(("single", src, ip, Path(mp), c))
    return out

def pick_fields(n=2):
    """Procedural multi-boil fields (proc*), chosen for higher ellipse count
    / coverage so the multi-boil story reads clearly."""
    masks = sorted(glob.glob(str(MIXED/"masks/proc*.png")))
    scored = [(m, cov(m)) for m in masks]
    # prefer mid-high coverage (clearly multiple boils, not a single blob)
    scored = [s for s in scored if 0.08 <= s[1] <= 0.45] or scored
    scored.sort(key=lambda s: -s[1])
    # spread picks so the two fields differ in density
    picks = [scored[0], scored[len(scored)//2]][:n]
    out = []
    for mp, c in picks:
        stem = os.path.splitext(os.path.basename(mp))[0]
        ip = MIXED/"images"/f"{stem}.png"
        if ip.exists():
            out.append(("field", stem, ip, Path(mp), c))
    return out

def main():
    cols = pick_singles(4) + pick_fields(2)
    n = len(cols)
    fig, ax = plt.subplots(2, n, figsize=(2.06*n, 4.5), dpi=170)
    for c, (kind, name, ip, mp, cv_) in enumerate(cols):
        img = thumb(ip)
        m = mbin(mp)
        ax[0, c].imshow(img)
        tag = "single" if kind == "single" else "field"
        ax[0, c].set_title(f"{tag}", fontsize=8, weight="bold",
                           color=("#0f766e" if kind == "single" else "#9a3412"))
        ax[1, c].imshow(overlay(img, m))
        for r in (0, 1):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        # outline the columns that are fields
        if kind == "field":
            for r in (0, 1):
                for s in ax[r, c].spines.values():
                    s.set_color("#9a3412"); s.set_linewidth(2.2)
    ax[0, 0].set_ylabel("generated", fontsize=10, weight="bold")
    ax[1, 0].set_ylabel("conditioning mask\n= label", fontsize=9.5,
                        weight="bold", color="#be185d")
    fig.suptitle("MaskCN: the conditioning mask is the label by construction "
                 "(zero manual annotation)\nsingles from a mask bank (scale 1.0); "
                 "procedural multi-boil fields (scale 1.3)",
                 fontsize=10.5, weight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(HERE/"maskcn_showcase.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(HERE/"maskcn_showcase.png", bbox_inches="tight", pad_inches=0.05, dpi=170)
    print(f"wrote maskcn_showcase ({n} cols: "
          f"{sum(1 for c in cols if c[0]=='single')} singles + "
          f"{sum(1 for c in cols if c[0]=='field')} fields)")
    for kind, name, ip, mp, cv_ in cols:
        print(f"  {kind:6s} {name:14s} cov={cv_:.3f} {ip.name}")

if __name__ == "__main__":
    main()
