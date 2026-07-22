#!/usr/bin/env python3
"""
Train a modern segmentation architecture on the real sand boil data and report
foreground IoU on the held-out test set. Designed to compare against the
SandBoilNet baseline (test IoU 55.84%).

Best practices: ImageNet-pretrained encoder, albumentations augmentation,
512x512, Dice+BCE loss (handles the ~3% foreground imbalance), AdamW + cosine,
early stopping on validation IoU. Torch/SMP only -- no TensorFlow.

usage:
  python train_segmenter.py --arch UnetPlusPlus --encoder efficientnet-b4 \
      --epochs 120 --out outputs/seg/unetpp_effb4 [--aug-dir data/augmented_mix2]
"""
import argparse, glob, json, os, time
import numpy as np
import cv2
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from PIL import Image

DATA = os.environ.get("SEG_DATA", "/home/pthapa/Dreambooth/data/sandboil_data")
SZ = 512
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Soft-target (fuzzy-boundary) label training: when ON, masks load as float
# probabilities with a smoothed rim instead of a hard 0/1 threshold, so the
# segmenter is trained against the no-crisp-edge nature of real boil rims
# (targets the boundary-tolerant IoU). The hard 0.5 threshold is STILL used for
# every reported METRIC, so numbers stay comparable to the binary runs.
SOFT_TARGETS = False
def _soft_blur(m):
    from scipy.ndimage import gaussian_filter
    return np.clip(gaussian_filter(m.astype(np.float32), sigma=max(1.0, m.shape[0] * 0.01)), 0.0, 1.0)

# Leak-free handcrafted feature infusion (DAU-FI Net idea, image-only -- NEVER
# the mask): Gabor (texture), Sobel (gradient), Canny (edges). 3 extra channels.
FEATURE_NAMES = ["gabor", "sobel", "canny"]
_MEAN_A, _STD_A = np.array(MEAN, np.float32), np.array(STD, np.float32)


def _gabor(gray):
    acc = np.zeros(gray.shape, np.float32)
    for theta in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        k = cv2.getGaborKernel((15, 15), 4.0, theta, 8.0, 0.5, 0, ktype=cv2.CV_32F)
        acc = np.maximum(acc, np.abs(cv2.filter2D(gray, cv2.CV_32F, k)))
    return acc


def compute_features(img):
    """Image-only handcrafted features. img: HxWx3 uint8 RGB -> HxW x3 float[0,1]."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sob = np.sqrt(gx * gx + gy * gy)
    can = cv2.Canny(img, 50, 150).astype(np.float32)
    gab = _gabor(gray)
    nrm = lambda a: a / a.max() if a.max() > 1e-6 else a
    return np.stack([nrm(gab), nrm(sob), can / 255.0], -1).astype(np.float32)


def pairs_from(split_dir, img_glob="images/*", mask_dir="masks", mask_ext=".png"):
    out = []
    for ip in sorted(glob.glob(os.path.join(split_dir, img_glob))):
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(split_dir, mask_dir, stem + mask_ext)
        if os.path.exists(mp):
            out.append((ip, mp))
    return out


class SegDS(Dataset):
    def __init__(self, pairs, tf, feats=False):
        self.pairs, self.tf, self.feats = pairs, tf, feats

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        if not os.path.exists(ip) or (mp is not None and not os.path.exists(mp)):
            return self.__getitem__((i + 1) % len(self.pairs))   # skip a file that vanished mid-run
        img = np.array(Image.open(ip).convert("RGB"))
        if mp is None:                                  # hard negative -> empty mask
            msk = np.zeros(img.shape[:2], np.float32)
        else:
            if SOFT_TARGETS:                                  # fuzzy-boundary soft label
                msk = _soft_blur(np.array(Image.open(mp).convert("L")).astype(np.float32) / 255.0)
            else:
                msk = (np.array(Image.open(mp).convert("L")) > 127).astype(np.float32)
        a = self.tf(image=img, mask=msk)
        if not self.feats:                              # standard RGB path (tf has norm tail)
            return a["image"], a["mask"].unsqueeze(0).float()
        # feature-infusion path: tf is tail-free, so a["image"] is augmented uint8 HWC
        aug = a["image"]
        feat = compute_features(aug)                    # HxWx3 in [0,1], from image only
        rgb = (aug.astype(np.float32) / 255.0 - _MEAN_A) / _STD_A
        x = np.concatenate([rgb, feat], -1).transpose(2, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(x)).float()
        m = torch.as_tensor(np.asarray(a["mask"]), dtype=torch.float32).unsqueeze(0)
        return x, m


def transforms(train, tail=True):
    """Heavy ~28-op online augmentation matching the project pipeline
    (lib/dataloader.py), ported to albumentations 2.x. Geometry is applied to
    image+mask jointly; photometric/noise/quality ops touch the image only.
    tail=False drops Normalize+ToTensor (used by the feature-infusion path, which
    computes handcrafted channels on the augmented uint8 image, then normalises)."""
    norm = [A.Normalize(mean=MEAN, std=STD), ToTensorV2()] if tail else []
    if not train:
        return A.Compose([A.Resize(SZ, SZ), *norm], is_check_shapes=False)
    return A.Compose([
        A.Resize(SZ, SZ),
        # --- geometric ---
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.20),
        A.Transpose(p=0.15),
        A.Rotate(limit=35, border_mode=0, p=0.35),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.06, 0.06), rotate=(-25, 25), p=0.30),
        A.Perspective(scale=(0.03, 0.08), p=0.15),
        A.OneOf([
            A.ElasticTransform(alpha=1.0, sigma=45.0),
            A.GridDistortion(num_steps=5, distort_limit=0.12),
            A.OpticalDistortion(distort_limit=0.10),
        ], p=0.25),
        # --- photometric / colour ---
        A.RandomBrightnessContrast(brightness_limit=0.22, contrast_limit=0.22, p=0.35),
        A.OneOf([
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.08),
            A.HueSaturationValue(hue_shift_limit=12, sat_shift_limit=15, val_shift_limit=12),
            A.RGBShift(r_shift_limit=10, g_shift_limit=10, b_shift_limit=10),
            A.RandomGamma(gamma_limit=(80, 120)),
        ], p=0.35),
        A.ChannelShuffle(p=0.10),
        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.20),
        # --- noise ---
        A.OneOf([A.GaussNoise(), A.ISONoise(), A.MultiplicativeNoise(multiplier=(0.92, 1.08))], p=0.20),
        A.PixelDropout(dropout_prob=0.01, p=0.10),
        A.CoarseDropout(p=0.12),
        # --- blur / sharpen ---
        A.OneOf([A.Blur(blur_limit=5), A.GaussianBlur(blur_limit=5),
                 A.MedianBlur(blur_limit=5), A.MotionBlur(blur_limit=5)], p=0.18),
        A.Sharpen(alpha=(0.1, 0.3), lightness=(0.8, 1.2), p=0.12),
        # --- compression / scale ---
        A.ImageCompression(p=0.12),
        A.Downscale(p=0.10),
        *norm,
    ], is_check_shapes=False)


def hparams_for(arch, encoder):
    """Per-architecture training hyperparameters. Transformers and ConvNeXt
    encoders need a lower LR (and more epochs) than ResNet/EfficientNet CNNs;
    heavy augmentation also slows convergence, hence the longer schedules."""
    enc = (encoder or "").lower()
    lr, bs, epochs, wd, patience = 1e-4, 8, 120, 1e-4, 30
    if arch in ("Segformer", "DPT") or "mit_" in enc:        # transformer
        lr, epochs, wd = 6e-5, 160, 1e-2
    elif "convnext" in enc:                                   # ConvNeXt encoder
        lr, epochs = 8e-5, 140
    if arch in ("RITnet",):                                   # from-scratch, no pretrain
        lr, epochs = 3e-4, 200
    return dict(lr=lr, bs=bs, epochs=epochs, wd=wd, patience=patience)


def build_model(arch, encoder, attn="", pretrained=True, in_channels=3):
    """Shared model factory (reused by the stacking driver)."""
    if attn in ("tcse", "texse", "atrousse"):           # custom sand-boil attention blocks
        import sys as _s
        _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from attn_mods import patch_smp
        patch_smp()
    if arch == "RITnet":
        import sys as _s
        _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from models_ritnet import RITnet
        return RITnet(in_ch=in_channels, classes=1)
    extra = {}
    if attn and arch in ("Unet", "UnetPlusPlus", "MAnet"):
        extra["decoder_attention_type"] = attn
    return smp.create_model(arch, encoder_name=encoder,
                            encoder_weights="imagenet" if pretrained else None,
                            in_channels=in_channels, classes=1, **extra)


def iou_over(loader, model):
    model.eval(); TP = FP = FN = TN = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEV); y = (y.to(DEV) > 0.5).long()      # metric GT always hard at 0.5
            p = (torch.sigmoid(model(x)) > 0.5).long()
            tp, fp, fn, tn = smp.metrics.get_stats(p, y, mode="binary")
            TP += tp.sum(); FP += fp.sum(); FN += fn.sum(); TN += tn.sum()
    iou = (TP / (TP + FP + FN + 1e-9)).item()       # dataset (micro) foreground IoU
    dice = (2 * TP / (2 * TP + FP + FN + 1e-9)).item()
    return iou, dice


def test_metrics(loader, model):
    """Full metric set for the final test eval (adds recall, FP-rate, bal-acc)."""
    model.eval(); TP = FP = FN = TN = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEV); y = (y.to(DEV) > 0.5).long()      # metric GT always hard at 0.5
            p = (torch.sigmoid(model(x)) > 0.5).long()
            tp, fp, fn, tn = smp.metrics.get_stats(p, y, mode="binary")
            TP += tp.sum().item(); FP += fp.sum().item(); FN += fn.sum().item(); TN += tn.sum().item()
    eps = 1e-9
    iou = TP / (TP + FP + FN + eps); dice = 2 * TP / (2 * TP + FP + FN + eps)
    recall = TP / (TP + FN + eps); fp_rate = FP / (FP + TN + eps)
    ba = 0.5 * (recall + TN / (TN + FP + eps))
    return iou, dice, recall, fp_rate, ba


def make_loss(name):
    """Loss selector. Default Dice+BCE. Tversky(a<b) penalises false-negatives
    harder (recall-favouring -> good for under-segmented fuzzy boil rims);
    Focal-Tversky adds a focusing exponent; Lovasz directly optimises IoU."""
    name = (name or "dicebce").lower()
    bce = nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode="binary")
    if name in ("dicebce", "dice+bce", ""):
        return lambda l, y: dice(l, y) + bce(l, y)
    if name == "tversky":
        tv = smp.losses.TverskyLoss(mode="binary", alpha=0.3, beta=0.7)
        return lambda l, y: tv(l, y) + bce(l, y)
    if name == "focaltversky":
        tv = smp.losses.TverskyLoss(mode="binary", alpha=0.3, beta=0.7, gamma=1.33)
        return lambda l, y: tv(l, y) + bce(l, y)
    if name == "focal":
        fl = smp.losses.FocalLoss(mode="binary")
        return lambda l, y: fl(l, y) + dice(l, y)
    if name == "lovasz":
        lv = smp.losses.LovaszLoss(mode="binary")
        return lambda l, y: lv(l, y) + 0.5 * bce(l, y)
    raise ValueError(f"unknown loss {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="UnetPlusPlus")
    ap.add_argument("--encoder", default="efficientnet-b4")
    ap.add_argument("--epochs", type=int, default=0, help="0 = per-architecture default")
    ap.add_argument("--bs", type=int, default=0, help="0 = per-architecture default")
    ap.add_argument("--lr", type=float, default=0.0, help="0 = per-architecture default")
    ap.add_argument("--patience", type=int, default=0, help="0 = per-architecture default")
    ap.add_argument("--aug-dir", default="", help="optional extra (image,mask) pool to add to training")
    ap.add_argument("--neg-dir", default="", help="dir of hard-negative images (no-boil); added with empty masks")
    ap.add_argument("--neg-max", type=int, default=300, help="cap negatives, prioritising highest confusion score")
    ap.add_argument("--attn", default="", help="decoder attention on skips: 'scse' (modern replacement for SandBoilNet's PCA attention)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--features", action="store_true",
                    help="leak-free handcrafted feature infusion: +Gabor/Sobel/Canny input channels")
    ap.add_argument("--px", type=int, default=512, help="train/test resolution (e.g. 1024)")
    ap.add_argument("--soft-targets", action="store_true",
                    help="fuzzy-boundary soft labels: float masks + smoothed rim (metrics still threshold at 0.5)")
    ap.add_argument("--loss", default="dicebce",
                    help="dicebce (default) | tversky | focaltversky | focal | lovasz")
    args = ap.parse_args()
    global SOFT_TARGETS
    SOFT_TARGETS = args.soft_targets
    if SOFT_TARGETS:
        print("[seg] SOFT-TARGET (fuzzy-boundary) labels ON; metrics still threshold at 0.5", flush=True)
    global SZ
    SZ = args.px                                        # override resolution (transforms read SZ at call time)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    train_pairs = pairs_from(f"{DATA}/train")
    test_pairs = pairs_from(f"{DATA}/test")
    # 85/15 train/val split for early stopping
    rng = np.random.RandomState(args.seed); idx = rng.permutation(len(train_pairs))
    n_val = max(8, int(0.15 * len(train_pairs)))
    val_pairs = [train_pairs[i] for i in idx[:n_val]]
    tr_pairs = [train_pairs[i] for i in idx[n_val:]]
    if args.aug_dir:
        ap_ = pairs_from(args.aug_dir, "images/*", "masks", ".png")
        tr_pairs += ap_
        print(f"[seg] + {len(ap_)} augmented pairs from {args.aug_dir}", flush=True)
    if args.neg_dir:
        negs = [n for n in glob.glob(os.path.join(args.neg_dir, "**", "*.png"), recursive=True)
                if "mask" not in n.lower() and "_confusion" not in n and "_prob" not in n]
        def cscore(p):                                  # hardest negatives first (most fooling)
            cj = os.path.splitext(p)[0] + "_confusion.json"
            try: return json.load(open(cj)).get("score", 0.0)
            except Exception: return 0.0
        negs.sort(key=cscore, reverse=True)
        negs = negs[:args.neg_max]
        tr_pairs += [(n, None) for n in negs]
        print(f"[seg] + {len(negs)} hard negatives (empty masks) from {args.neg_dir}", flush=True)
    print(f"[seg] train={len(tr_pairs)} val={len(val_pairs)} test={len(test_pairs)} "
          f"| {args.arch}/{args.encoder} @ {SZ}px", flush=True)

    hp = hparams_for(args.arch, args.encoder)
    epochs   = args.epochs   or hp["epochs"]
    bs       = args.bs       or hp["bs"]
    lr       = args.lr       or hp["lr"]
    patience = args.patience or hp["patience"]
    wd = hp["wd"]
    print(f"[seg] hparams: lr={lr} bs={bs} epochs={epochs} wd={wd} patience={patience}", flush=True)

    dl = lambda ds, sh: DataLoader(ds, batch_size=bs, shuffle=sh, num_workers=4, pin_memory=True, drop_last=sh)
    ft = args.features
    in_ch = 3 + len(FEATURE_NAMES) if ft else 3
    tr = dl(SegDS(tr_pairs, transforms(True, tail=not ft), feats=ft), True)
    va = dl(SegDS(val_pairs, transforms(False, tail=not ft), feats=ft), False)
    te = dl(SegDS(test_pairs, transforms(False, tail=not ft), feats=ft), False)

    model = build_model(args.arch, args.encoder, args.attn, in_channels=in_ch).to(DEV)
    if ft:
        print(f"[seg] feature-infusion ON: +{FEATURE_NAMES} -> {in_ch} input channels", flush=True)
    nparams = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[seg] params={nparams:.1f}M  attn={args.attn or 'none'}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warm = 5                                              # LR warmup (stabilises transformers) then cosine
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warm)),
    ], milestones=[warm])
    lossfn = make_loss(args.loss)
    print(f"[seg] loss = {args.loss}", flush=True)
    scaler = torch.cuda.amp.GradScaler()

    best_val, best_ep, since = -1, -1, 0
    for ep in range(epochs):
        model.train(); t0 = time.time()
        for x, y in tr:
            x = x.to(DEV); y = y.to(DEV)
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                logits = model(x); loss = lossfn(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # grad clipping
            scaler.step(opt); scaler.update()
        sched.step()
        val_iou, _ = iou_over(va, model)
        if val_iou > best_val:
            best_val, best_ep, since = val_iou, ep, 0
            torch.save(model.state_dict(), os.path.join(args.out, "best.pth"))
        else:
            since += 1
        if ep % 5 == 0 or since == 0:
            print(f"  ep{ep:3d} val_IoU={val_iou:.4f} best={best_val:.4f}@{best_ep} ({time.time()-t0:.1f}s)", flush=True)
        if since >= patience:
            print(f"[seg] early stop at ep{ep} (no val gain for {patience})", flush=True); break

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pth")))
    test_iou, test_dice, test_recall, test_fpr, test_ba = test_metrics(te, model)
    res = {"arch": args.arch, "encoder": args.encoder, "px": SZ,
           "loss": args.loss, "aug_dir": args.aug_dir or None,
           "n_train": len(tr_pairs), "best_val_iou": round(best_val, 4),
           "test_iou": round(test_iou, 4), "test_dice": round(test_dice, 4),
           "test_recall": round(test_recall, 4), "test_fp_rate": round(test_fpr, 4),
           "test_bal_acc": round(test_ba, 4), "baseline_sandboilnet_iou": 0.5584}
    json.dump(res, open(os.path.join(args.out, "result.json"), "w"), indent=2)
    print(f"\n[seg] RESULT {args.arch}/{args.encoder}: TEST IoU={test_iou:.4f} "
          f"Dice={test_dice:.4f}  (SandBoilNet baseline 0.5584)", flush=True)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
