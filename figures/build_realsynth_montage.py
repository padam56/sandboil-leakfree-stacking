"""Paper 2 (Data-sources subsection): real boils beside Paper-1 synthetics.

Each column pairs a real parent (top) with its best-fidelity source-tagged
synthetic descendant (bottom), from data/augmented_mix2. These records carry a
`source_image_id` parent (the leak-free filter input) -- contrasting with the
parentless, mask-conditioned MaskCN pool (Fig. maskcn_showcase).

Curation: pick the highest CLIP-score descendant per source (V4 preset, the
texture-faithful Canny+Normal+HED preset), keeping only the strongest columns
and skipping low-fidelity / off-topic parents.
"""
from __future__ import annotations
import json, os
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
AUG = ROOT/"data/augmented_mix2"
HERE = Path(__file__).parent
SZ = 384
NCOL = 6

# parents flagged as weak / off-topic in the prior render (bare terrain, green
# field) -- skip so every column is a clear, high-fidelity boil pair.
SKIP = {"img_(127)", "img_(4)"}

def thumb(p):
    return np.asarray(Image.open(p).convert("RGB").resize((SZ, SZ)))/255.0

def parent_path(src):
    for base in ["data/best_sandboils/images", "data/sandboil_data/train/images"]:
        for ext in (".jpg", ".png"):
            p = ROOT/base/f"{src}{ext}"
            if p.exists():
                return p
    return None

def main():
    rows = [json.loads(l) for l in open(AUG/"manifest.jsonl") if l.strip()]
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    # best (highest clip_score, V4 preferred) descendant per source
    cands = []
    for src, rs in by_src.items():
        if src in SKIP:
            continue
        par = parent_path(src)
        if par is None:
            continue
        rs = sorted(rs, key=lambda r: (r.get("preset") == "V4", r.get("clip_score", 0)),
                    reverse=True)
        best = rs[0]
        kid = AUG/best["image"]
        if kid.exists():
            cands.append((best.get("clip_score", 0), src, best.get("preset", "?"), par, kid))
    cands.sort(key=lambda c: -c[0])
    pairs = cands[:NCOL]

    fig, ax = plt.subplots(2, len(pairs), figsize=(2.06*len(pairs), 4.75), dpi=170)
    for c, (cs, src, preset, rp, kp) in enumerate(pairs):
        ax[0, c].imshow(thumb(rp))
        ax[1, c].imshow(thumb(kp))
        # per-column fidelity only (CLIP image-text alignment); the raw dataset
        # filename and internal preset code are intentionally not rendered
        ax[1, c].set_title(f"CLIP {cs:.2f}", fontsize=7.6, color="#1d4ed8", pad=3)
        for r in (0, 1):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    ax[0, 0].set_ylabel("real", fontsize=10, weight="bold")
    ax[1, 0].set_ylabel("synthetic", fontsize=10, weight="bold", color="#1d4ed8")
    fig.suptitle("Real sand boils and their diffusion-generated synthetic descendants "
                 "(source-tagged augmented mix; best-fidelity column per parent)",
                 fontsize=11, weight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(HERE/"realsynth_montage.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(HERE/"realsynth_montage.png", bbox_inches="tight", pad_inches=0.05, dpi=170)
    print(f"wrote realsynth_montage ({len(pairs)} pairs)")
    for cs, src, preset, rp, kp in pairs:
        print(f"  {src:12s} {preset:3s} clip={cs:.3f}")

if __name__ == "__main__":
    main()
