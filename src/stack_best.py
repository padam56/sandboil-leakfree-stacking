#!/usr/bin/env python3
"""
Best-levers stack: push the point estimate by (a) replacing the enhanced cube's
weakest member (scse+feats, ~0.61) with the strongest single lever found by the
ablations (texse + feature-infusion, ~0.688), and (b) adding test-time
augmentation (identity + hflip + vflip + both, averaged) at inference.

Members (REAL-ONLY, 204-era folds/seed identical to stack_real/enhanced):
  1. Unet / convnext_small / scse            (champion, reuse stack_enhanced)
  2. Unet / convnext_small / texse           (reuse stack_enhanced)
  3. Unet / convnext_small / texse + feats   (NEW, the best single lever)
  4. Segformer / mit_b2                        (reuse)
  5. FPN / convnext_small                      (reuse)

Only member 3 is trained here; 1,2,4,5 are symlinked from stack_enhanced. Then a
TTA sweep fits per-arch temperature + a per-pixel combiner on the (non-TTA) OOF
cube and evaluates the TTA-averaged test cube at threshold 0.5 and at an
OOF-tuned threshold (leak-free). Run with SEG_DATA=~/scratch/data204.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_segmenter import DATA, DEV, SZ, SegDS, build_model, hparams_for, pairs_from, transforms
import segmentation_models_pytorch as smp

ROOT = os.environ.get("STACK_ROOT", "/home/pthapa/Dreambooth/outputs/stack_best")
ENH = "/home/pthapa/Dreambooth/outputs/stack_enhanced"

# (arch, encoder, attn, feats)
BASE = [
    ("Unet", "tu-convnext_small", "scse", False),
    ("Unet", "tu-convnext_small", "texse", False),
    ("Unet", "tu-convnext_small", "texse", True),   # NEW: best single lever
    ("Segformer", "mit_b2", "", False),
    ("FPN", "tu-convnext_small", "", False),
]
# which members reuse an already-trained cube (member 3 = None -> train here)
REUSE = {
    "Unet_tu-convnext_small_scse": ENH,
    "Unet_tu-convnext_small_texse": ENH,
    "Segformer_mit_b2": ENH,
    "FPN_tu-convnext_small": ENH,
}


def member_name(arch, enc, attn, feats):
    return f"{arch}_{enc}{('_' + attn) if attn else ''}{'_feats' if feats else ''}"


def adir(arch, enc, attn, feats, f):
    return os.path.join(ROOT, f"{member_name(arch, enc, attn, feats)}_fold{f}")


def fold_val_sets(n, k, seed=42):
    idx = np.random.RandomState(seed).permutation(n)
    return [np.sort(idx[i::k]) for i in range(k)]


def fold_seed(base, ai, f):
    return int(base + ai * 1000 + f)


def train_one(tr_pairs, val_pairs, arch, enc, attn, feats, seed, patience=12):
    hp = hparams_for(arch, enc)
    lr, bs, epochs = hp["lr"], hp["bs"], hp["epochs"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(arch, enc, attn, in_channels=6 if feats else 3).to(DEV)
    dl = DataLoader(SegDS(tr_pairs, transforms(True, tail=not feats), feats=feats),
                    batch_size=bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    va = DataLoader(SegDS(val_pairs, transforms(False, tail=not feats), feats=feats),
                    batch_size=bs, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dice = smp.losses.DiceLoss(mode="binary")
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler()

    def val_iou():
        model.eval(); TP = FP = FN = 0
        with torch.no_grad():
            for x, y in va:
                x = x.to(DEV); y = y.to(DEV).long()
                p = (torch.sigmoid(model(x)) > 0.5).long()
                tp, fp, fn, tn = smp.metrics.get_stats(p, y, mode="binary")
                TP += tp.sum(); FP += fp.sum(); FN += fn.sum()
        return (TP / (TP + FP + FN + 1e-9)).item()

    best, best_state, since = -1, None, 0
    for ep in range(epochs):
        model.train()
        for x, y in dl:
            x = x.to(DEV); y = y.to(DEV)
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = dice(logits, y) + bce(logits, y)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        sched.step()
        vi = val_iou()
        if vi > best:
            best, best_state, since = vi, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            since += 1
        if since >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best


@torch.no_grad()
def tta_predict(model, pairs, feats):
    """Test-time augmentation: average sigmoid over {id, hflip, vflip, hv}."""
    model.eval()
    dl = DataLoader(SegDS(pairs, transforms(False, tail=not feats), feats=feats),
                    batch_size=8, num_workers=4)
    out = []
    for x, _y in dl:
        x = x.to(DEV)
        acc = torch.sigmoid(model(x))
        acc = acc + torch.flip(torch.sigmoid(model(torch.flip(x, [3]))), [3])   # hflip
        acc = acc + torch.flip(torch.sigmoid(model(torch.flip(x, [2]))), [2])   # vflip
        acc = acc + torch.flip(torch.sigmoid(model(torch.flip(x, [2, 3]))), [2, 3])
        out.append((acc[:, 0] / 4.0).cpu().numpy().astype(np.float16))
    return np.concatenate(out, 0)


@torch.no_grad()
def plain_predict(model, pairs, feats):
    model.eval()
    dl = DataLoader(SegDS(pairs, transforms(False, tail=not feats), feats=feats),
                    batch_size=8, num_workers=4)
    out = []
    for x, _y in dl:
        out.append(torch.sigmoid(model(x.to(DEV)))[:, 0].cpu().numpy().astype(np.float16))
    return np.concatenate(out, 0)


def gt_masks(pairs):
    from PIL import Image
    g = np.zeros((len(pairs), SZ, SZ), np.uint8)
    for i, (_ip, mp) in enumerate(pairs):
        g[i] = (np.array(Image.open(mp).convert("L").resize((SZ, SZ), Image.NEAREST)) > 127).astype(np.uint8)
    return g


def iou_from_pred(prob, gt, thr=0.5):
    p = (prob > thr).astype(np.uint8)
    return (p & gt).sum() / ((p | gt).sum() + 1e-9)


def miou(P, G, thr=0.5):
    return float(np.mean([iou_from_pred(P[i], G[i], thr) for i in range(len(G))]))


def fit_temperature(prob, gt, sub=1_000_000):
    eps = 1e-6
    p = np.clip(prob.reshape(-1).astype(np.float32), eps, 1 - eps)
    y = gt.reshape(-1).astype(np.float32)
    if len(y) > sub:
        s = np.random.RandomState(0).choice(len(y), sub, replace=False); p, y = p[s], y[s]
    logit = np.log(p / (1 - p)); best_T, best_nll = 1.0, 1e18
    for T in np.linspace(0.5, 3.0, 26):
        q = np.clip(1 / (1 + np.exp(-logit / T)), eps, 1 - eps)
        nll = -(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T


def calibrate(prob, T):
    eps = 1e-6
    p = np.clip(prob.astype(np.float32), eps, 1 - eps)
    return 1 / (1 + np.exp(-(np.log(p / (1 - p))) / T))


def oof_tuned_threshold(oof, gt):
    best_t, best_v = 0.5, -1
    for t in np.arange(0.30, 0.71, 0.02):
        v = miou(oof, gt, t)
        if v > best_v:
            best_v, best_t = v, float(t)
    return best_t, best_v


def load_weights_dir(arch, enc, attn, feats, f):
    """Where fold f's best.pth + oof/idx live (reuse cube if applicable)."""
    name = member_name(arch, enc, attn, feats)
    root = REUSE.get(name, ROOT)
    return os.path.join(root, f"{name}_fold{f}")


def cmd_train_folds(args):
    train = pairs_from(f"{DATA}/train"); test = pairs_from(f"{DATA}/test")
    assert len(train) == 204, f"need 204-era root, got {len(train)}"
    folds = fold_val_sets(len(train), args.k, args.seed)
    for ai, (arch, enc, attn, feats) in enumerate(BASE):
        name = member_name(arch, enc, attn, feats)
        if name in REUSE:
            print(f"[best] reuse {name} from {REUSE[name]}", flush=True); continue
        for f in range(args.k):
            d = adir(arch, enc, attn, feats, f); os.makedirs(d, exist_ok=True)
            if os.path.exists(os.path.join(d, "best.pth")) and not args.overwrite:
                print(f"[best] skip {os.path.basename(d)}", flush=True); continue
            val_idx = set(folds[f].tolist())
            tr = [train[i] for i in range(len(train)) if i not in val_idx]
            va = [train[i] for i in folds[f]]
            t0 = time.time()
            model, vb = train_one(tr, va, arch, enc, attn, feats, fold_seed(args.seed, ai, f))
            np.save(os.path.join(d, "oof_idx.npy"), folds[f])
            np.save(os.path.join(d, "oof_probs.npy"), plain_predict(model, va, feats))
            torch.save(model.state_dict(), os.path.join(d, "best.pth"))
            del model; torch.cuda.empty_cache()
            print(f"[best] {os.path.basename(d)}: val_IoU={vb:.4f} ({time.time()-t0:.0f}s)", flush=True)


def cmd_sweep(args):
    train = pairs_from(f"{DATA}/train"); test = pairs_from(f"{DATA}/test")
    tr_gt, te_gt = gt_masks(train), gt_masks(test)
    na = len(BASE)
    oof = np.zeros((len(train), SZ, SZ, na), np.float32)
    tst = np.zeros((len(test), SZ, SZ, na), np.float32)
    temps = []
    for ai, (arch, enc, attn, feats) in enumerate(BASE):
        acc = np.zeros((len(test), SZ, SZ), np.float32)
        for f in range(args.k):
            wd = load_weights_dir(arch, enc, attn, feats, f)
            idx = np.load(os.path.join(wd, "oof_idx.npy"))
            oof[idx, :, :, ai] = np.load(os.path.join(wd, "oof_probs.npy")).astype(np.float32)
            model = build_model(arch, enc, attn, in_channels=6 if feats else 3).to(DEV)
            model.load_state_dict(torch.load(os.path.join(wd, "best.pth"), map_location=DEV))
            acc += tta_predict(model, test, feats).astype(np.float32)
            del model; torch.cuda.empty_cache()
        T = fit_temperature(oof[:, :, :, ai], tr_gt)
        oof[:, :, :, ai] = calibrate(oof[:, :, :, ai], T)
        tst[:, :, :, ai] = calibrate(acc / args.k, T)
        temps.append(T)
        print(f"[best] {member_name(arch, enc, attn, feats):38s} T={T:.2f} "
              f"single(TTA)={miou(tst[:, :, :, ai], te_gt):.4f}", flush=True)

    singles = {member_name(*m): miou(tst[:, :, :, a], te_gt) for a, m in enumerate(BASE)}
    mean_ens = miou(tst.mean(-1), te_gt)
    from sklearn.linear_model import LogisticRegression
    X, Y = oof.reshape(-1, na), tr_gt.reshape(-1)
    s = np.random.RandomState(0).choice(len(Y), min(2_000_000, len(Y)), replace=False)
    clf = LogisticRegression(max_iter=500, C=1.0).fit(X[s], Y[s])
    w, b = clf.coef_.ravel(), float(clf.intercept_[0])
    lr_oof = 1 / (1 + np.exp(-((oof * w).sum(-1) + b)))
    lr_tst = 1 / (1 + np.exp(-((tst * w).sum(-1) + b)))
    thr, oof_v = oof_tuned_threshold(lr_oof, tr_gt)
    out = {"members": [member_name(*m) for m in BASE], "temps": temps, "tta": True,
           "singles": singles, "mean_ensemble": mean_ens,
           "lr_stack@0.5": miou(lr_tst, te_gt, 0.5),
           "lr_stack@oof_thr": miou(lr_tst, te_gt, thr), "oof_thr": thr,
           "mean_ens@oof_thr": miou(tst.mean(-1), te_gt, oof_tuned_threshold(oof.mean(-1), tr_gt)[0])}
    os.makedirs(ROOT, exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "best_sweep.json"), "w"), indent=1)
    print(f"\n[best] singles: { {k: round(v,4) for k,v in singles.items()} }")
    print(f"[best] mean ens {mean_ens:.4f} | LR@0.5 {out['lr_stack@0.5']:.4f} | "
          f"LR@thr({thr:.2f}) {out['lr_stack@oof_thr']:.4f}", flush=True)
    print(f"[best] >>> best-levers stacked (TTA): {out['lr_stack@oof_thr']:.4f} "
          f"vs enhanced 0.6526 vs champion 0.6475 <<<", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train_folds", "sweep", "all"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    if args.cmd in ("train_folds", "all"):
        cmd_train_folds(args)
    if args.cmd in ("sweep", "all"):
        cmd_sweep(args)


if __name__ == "__main__":
    main()
