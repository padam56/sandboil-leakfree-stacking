"""The heavy ~29-op augmentation pipeline applied to one training image.

Shows the original (image+mask) and nine augmented views with the mask
co-transformed. The pipeline is imported from scripts/train_segmenter so the
figure cannot drift from the reported profile; only the Normalize/ToTensor
tail is dropped so the result stays viewable.
"""
from __future__ import annotations
import glob, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import albumentations as A

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT/"data/sandboil_data/train"
HERE = Path(__file__).parent
SZ = 512  # matches train_segmenter.SZ; the imported pipeline resizes to it

sys.path.insert(0, str(ROOT/"scripts"))
from train_segmenter import transforms as train_transforms  # noqa: E402

# Display names, deliberately worded to match the "Operation" column of
# Table~\ref{tab:aug_ops} so a reader can map a panel title straight to the table.
NAMES = {
    "HorizontalFlip": "h-flip", "VerticalFlip": "v-flip",
    "RandomRotate90": "rot90$^\\circ$", "Transpose": "transpose",
    "Rotate": "rotate", "Affine": "affine", "Perspective": "perspective",
    "ElasticTransform": "elastic", "GridDistortion": "grid distort",
    "OpticalDistortion": "optical distort",
    "RandomBrightnessContrast": "bright/contrast", "ColorJitter": "colour jitter",
    "HueSaturationValue": "HSV", "RGBShift": "RGB-shift", "RandomGamma": "gamma",
    "ChannelShuffle": "channel shuffle", "CLAHE": "CLAHE",
    "GaussNoise": "Gaussian noise", "ISONoise": "ISO noise",
    "MultiplicativeNoise": "mult. noise",
    "PixelDropout": "pixel dropout", "CoarseDropout": "coarse dropout",
    "Blur": "blur", "GaussianBlur": "Gaussian blur", "MedianBlur": "median blur",
    "MotionBlur": "motion blur", "Sharpen": "sharpen",
    "ImageCompression": "JPEG", "Downscale": "downscale",
}
SKIP = {"Resize", "Normalize", "ToTensorV2"}  # not augmentation; always applied


def applied_ops(node):
    """Walk a ReplayCompose replay tree and return the leaf ops that fired.
    OneOf blocks nest, so recurse; a container that did not fire prunes its
    whole subtree (albumentations still records the children's own flags)."""
    out = []
    for tr in node.get("transforms", []):
        cls = tr["__class_fullname__"].split(".")[-1]
        if not tr.get("applied"):
            continue
        if tr.get("transforms"):          # container (OneOf/Compose): recurse
            out += applied_ops(tr)
        elif cls not in SKIP:
            out.append(NAMES.get(cls, cls))
    return out


def main():
    imgs = sorted(glob.glob(str(TRAIN/"images/*")))
    ip = imgs[len(imgs)//3]
    stem = os.path.splitext(os.path.basename(ip))[0]
    img = np.asarray(Image.open(ip).convert("RGB").resize((SZ, SZ)))
    msk = (np.asarray(Image.open(TRAIN/"masks"/f"{stem}.png")
                      .convert("L").resize((SZ, SZ), Image.NEAREST)) > 127).astype(np.uint8)

    base = train_transforms(train=True, tail=False)   # the real training profile
    rc = A.ReplayCompose(list(base.transforms), is_check_shapes=False)

    def ovr(im, m):
        # tint the mask AND draw a crisp boundary so the co-transformed label
        # stays legible after geometry/photometry distortions
        o = im.astype(np.float32)/255.0
        for ch, col in enumerate((0.12, 0.35, 0.95)):
            o[..., ch] = np.where(m > 0, 0.55*o[..., ch]+0.45*col, o[..., ch])
        # 2px edge band from a binary gradient (no scipy needed)
        mb = (m > 0).astype(np.float32)
        gx = np.abs(np.diff(mb, axis=1, prepend=mb[:, :1]))
        gy = np.abs(np.diff(mb, axis=0, prepend=mb[:1, :]))
        edge = (gx+gy) > 0
        edge = edge | np.roll(edge, 1, 0) | np.roll(edge, -1, 0) | np.roll(edge, 1, 1) | np.roll(edge, -1, 1)
        o[edge] = np.array([1.0, 1.0, 0.0])           # yellow outline
        return np.clip(o, 0, 1)

    fig, ax = plt.subplots(2, 5, figsize=(13.5, 6.6), dpi=200)
    ax = ax.ravel()
    ax[0].imshow(ovr(img, msk)); ax[0].set_title("original", fontsize=10, weight="bold")

    # Nine illustrative draws. Sampling nine i.i.d. draws leaves the figure
    # geometry-dominated (h-flip/v-flip alone carry p=0.5, while the photometric,
    # noise, and dropout stages sit at p<=0.35), so the panels would not show the
    # breadth the caption claims. Instead: enumerate a fixed seed range, then
    # greedily pick the nine draws that between them cover the most distinct
    # operations. The replay record is used only to score that coverage; the
    # panels are labelled by index, so no panel claims a specific op.
    pool = []
    for seed in range(1, 401):
        np.random.seed(seed)
        out = rc(image=img, mask=msk)
        ops = applied_ops(out["replay"])
        if len(ops) >= 2:
            pool.append((seed, ops, out))

    chosen, covered = [], set()
    while len(chosen) < 9:
        # most-new-ops first; ties break on fewer total ops (a lighter draw reads
        # more clearly as one panel) then on seed, so the choice is deterministic
        best = max(pool, key=lambda c: (len(set(c[1]) - covered), -len(c[1]), -c[0]))
        chosen.append(best); covered |= set(best[1]); pool.remove(best)
    chosen.sort(key=lambda c: c[0])

    for k, (seed, ops, out) in enumerate(chosen, start=1):
        ax[k].imshow(ovr(out["image"], out["mask"]))
        ax[k].set_title(f"aug {k}", fontsize=9)
        print(f"panel aug {k}: seed={seed} ops={ops}")
    print(f"distinct ops shown: {len(covered)}/{len(NAMES)} -> {sorted(covered)}")
    print(f"never shown: {sorted(set(NAMES.values()) - covered)}")

    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Heavy train-time augmentation ($\\approx$29 albumentation operations); "
                 "the mask is co-transformed (yellow outline = label)",
                 fontsize=12, weight="bold", y=0.99)
    # h_pad gives the second-row titles ("aug 5"..) clearance from the first
    # row's images so they are not clipped/overlapped
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.8)
    fig.savefig(HERE/"aug_showcase.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(HERE/"aug_showcase.png", bbox_inches="tight", pad_inches=0.05, dpi=200)
    print("wrote aug_showcase")


if __name__ == "__main__":
    main()
