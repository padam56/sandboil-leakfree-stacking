#!/usr/bin/env python3
"""
Copy-paste augmentation pool (Ghiasi et al. 2021 style) as a trivial-baseline
foil for the diffusion pipeline. For each real training image we synthesise a
new (image, mask) pair by pasting 1-3 real sand-boil regions, cropped with their
ground-truth masks from OTHER training images, onto it at random scale/position
with feathered alpha edges. Source-tagged so the leak-free per-fold filter and
the single-split protocol both apply unchanged.

Output: data/synth_pool_copypaste/{images,masks,manifest.jsonl}
Run (CPU): SEG_DATA=~/scratch/data204 dl_venv/bin/python scripts/make_copypaste_pool.py
"""
import glob
import json
import os

import numpy as np
from PIL import Image, ImageFilter

DATA = os.environ.get("SEG_DATA", "/home/pthapa/scratch/data204")
OUT = "/home/pthapa/Dreambooth/data/synth_pool_copypaste"
N_PER_IMAGE = 2          # variants per base image -> ~408 samples
RNG = np.random.RandomState(42)


def pairs(split):
    o = []
    for ip in sorted(glob.glob(f"{DATA}/{split}/images/*")):
        s = os.path.splitext(os.path.basename(ip))[0]
        mp = f"{DATA}/{split}/masks/{s}.png"
        if os.path.exists(mp):
            o.append((ip, mp, s))
    return o


def boil_instances(train):
    """Extract tight bbox crops of connected boil regions with their masks."""
    from scipy import ndimage
    inst = []
    for ip, mp, sid in train:
        m = np.array(Image.open(mp).convert("L")) > 127
        if m.sum() < 200:
            continue
        lab, n = ndimage.label(m)
        img = np.array(Image.open(ip).convert("RGB"))
        for k in range(1, n + 1):
            ys, xs = np.where(lab == k)
            if len(ys) < 200:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            crop = img[y0:y1 + 1, x0:x1 + 1]
            cmask = (lab[y0:y1 + 1, x0:x1 + 1] == k).astype(np.uint8) * 255
            inst.append((crop, cmask, sid))
    return inst


def paste(base_img, base_mask, inst, rng):
    H, W = base_img.shape[:2]
    img = base_img.copy()
    msk = base_mask.copy()
    used = []
    for _ in range(rng.randint(1, 4)):
        crop, cmask, sid = inst[rng.randint(len(inst))]
        scale = rng.uniform(0.6, 1.3)
        nh = max(8, int(crop.shape[0] * scale))
        nw = max(8, int(crop.shape[1] * scale))
        if nh >= H or nw >= W:
            continue
        c = np.array(Image.fromarray(crop).resize((nw, nh)))
        a = np.array(Image.fromarray(cmask).resize((nw, nh)).filter(ImageFilter.GaussianBlur(1.5)))
        y = rng.randint(0, H - nh)
        x = rng.randint(0, W - nw)
        alpha = (a.astype(np.float32) / 255.0)[..., None]
        img[y:y + nh, x:x + nw] = (alpha * c + (1 - alpha) * img[y:y + nh, x:x + nw]).astype(np.uint8)
        msk[y:y + nh, x:x + nw] = np.maximum(msk[y:y + nh, x:x + nw], (a > 127).astype(np.uint8) * 255)
        used.append(sid)
    return img, msk, used


def main():
    os.makedirs(f"{OUT}/images", exist_ok=True)
    os.makedirs(f"{OUT}/masks", exist_ok=True)
    train = pairs("train")
    inst = boil_instances(train)
    print(f"[cp] {len(train)} train images, {len(inst)} boil instances")
    man = open(f"{OUT}/manifest.jsonl", "w")
    n = 0
    for ip, mp, sid in train:
        base = np.array(Image.open(ip).convert("RGB"))
        bmask = np.array(Image.open(mp).convert("L"))
        bmask = (bmask > 127).astype(np.uint8) * 255
        for v in range(N_PER_IMAGE):
            img, msk, used = paste(base, bmask, inst, RNG)
            name = f"{sid}_cp{v}.png"
            Image.fromarray(img).save(f"{OUT}/images/{name}")
            Image.fromarray(msk).save(f"{OUT}/masks/{name}")
            man.write(json.dumps({"image": f"images/{name}", "mask": f"masks/{name}",
                                  "source": sid}) + "\n")
            n += 1
    man.close()
    print(f"[cp] wrote {n} copy-paste samples to {OUT}")


if __name__ == "__main__":
    main()
