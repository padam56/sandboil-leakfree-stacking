#!/usr/bin/env python3
"""
PyTorch 5-Fold CV stacking ensemble for sand boil segmentation (Paper-2 method),
faithful to the project's stacking flowchart:

  5 archs x 5 folds  ->  OOF cube  ->  per-arch temperature calibration
  ->  per-pixel meta-learner  ->  stacked inference on the held-out REAL test set.

Leak-safety (the two things that make CV stacking valid here):
  * K-fold split on REAL train only. The held-out fold is BOTH the early-stopping
    validation (no synth, no aug) AND the OOF target -> every real train image is
    predicted only by a model that never trained on it.
  * SOURCE-TAGGED per-fold synthetic filter: a synthetic image is admitted to
    fold f's training ONLY IF its real parent (source_id) is in fold f's real
    TRAIN split. Synth derived from a val-fold image is dropped -> no leak.

Stages: train_folds -> meta -> infer (or `all`). Resumable.
Base learners are the diverse ablation winners (edit BASE).
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_segmenter import DATA, DEV, SZ, build_model, transforms, SegDS, pairs_from
import segmentation_models_pytorch as smp

ROOT = os.environ.get("STACK_ROOT", "/home/pthapa/Dreambooth/outputs/stack")

# Diverse base learners from the multi-seed ablation (CNN + transformer + 2nd CNN).
# RITnet dropped (0.26 from-scratch). Add 2 more for a 5-model ensemble if desired.
BASE = [
    ("Unet", "tu-convnext_small", "scse"),    # updated SandBoilNet (attn U-Net), 0.659
    ("Segformer", "mit_b2", ""),               # transformer, 0.657
    ("FPN", "tu-convnext_small", ""),          # pyramid / multi-scale, 0.657
    ("UnetPlusPlus", "efficientnet-b4", ""),   # nested CNN, 0.622
    ("DeepLabV3Plus", "efficientnet-b4", ""),  # atrous, 0.628
]


def fold_val_sets(n, k, seed=42):
    idx = np.random.RandomState(seed).permutation(n)
    return [np.sort(idx[i::k]) for i in range(k)]


def fold_seed(base, ai, f):
    return int(base + ai * 1000 + f)


def src_of_real(pair):
    return os.path.splitext(os.path.basename(pair[0]))[0]      # img_(N).jpg -> img_(N)


def load_aug_with_source(aug_dir):
    """Return [(img, mask, source_id)] from a selected-mix manifest (source-tagged)."""
    out = []
    mani = os.path.join(aug_dir, "manifest.jsonl")
    if not os.path.exists(mani):
        return out
    for line in open(mani):
        if not line.strip():
            continue
        r = json.loads(line)
        ip = os.path.join(aug_dir, r["image"])
        mp = os.path.join(aug_dir, r["mask"]) if r.get("mask") else None
        if mp and os.path.exists(ip) and os.path.exists(mp):
            out.append((ip, mp, r.get("source", "")))
    return out


def train_one(tr_pairs, val_pairs, arch, enc, attn, epochs, seed, patience=12, lr=0.0, bs=0):
    from train_segmenter import hparams_for
    hp=hparams_for(arch,enc); lr=lr or hp['lr']; bs=bs or hp['bs']; epochs=epochs or hp['epochs']
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(arch, enc, attn).to(DEV)
    dl = DataLoader(SegDS(tr_pairs, transforms(True)), batch_size=bs, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=True)
    va = DataLoader(SegDS(val_pairs, transforms(False)), batch_size=bs, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dice = smp.losses.DiceLoss(mode="binary"); bce = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler()

    def val_iou():
        model.eval(); TP=FP=FN=0
        with torch.no_grad():
            for x, y in va:
                x=x.to(DEV); y=y.to(DEV).long()
                p=(torch.sigmoid(model(x))>0.5).long()
                tp,fp,fn,tn=smp.metrics.get_stats(p,y,mode="binary"); TP+=tp.sum();FP+=fp.sum();FN+=fn.sum()
        return (TP/(TP+FP+FN+1e-9)).item()

    best, best_state, since = -1, None, 0
    for ep in range(epochs):
        model.train()
        for x, y in dl:
            x=x.to(DEV); y=y.to(DEV)
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                logits = model(x)                 # single forward pass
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
def predict_probs(model, pairs):
    model.eval(); tf = transforms(False)
    out = np.zeros((len(pairs), SZ, SZ), np.float16)
    for i, (ip, mp) in enumerate([(p[0], p[1]) for p in pairs]):
        img = np.array(Image.open(ip).convert("RGB"))
        x = tf(image=img, mask=np.zeros(img.shape[:2], np.float32))["image"].unsqueeze(0).to(DEV)
        out[i] = torch.sigmoid(model(x))[0, 0].cpu().numpy().astype(np.float16)
    return out


def gt_masks(pairs):
    g = np.zeros((len(pairs), SZ, SZ), np.uint8)
    for i, (ip, mp) in enumerate([(p[0], p[1]) for p in pairs]):
        m = np.array(Image.open(mp).convert("L").resize((SZ, SZ), Image.NEAREST)) > 127
        g[i] = m.astype(np.uint8)
    return g


def iou_from_pred(prob, gt, thr=0.5):
    p = (prob > thr).astype(np.uint8)
    return (p & gt).sum() / ((p | gt).sum() + 1e-9)


def fit_temperature(prob, gt, sub=1_000_000):
    """Per-arch temperature T minimising BCE(sigmoid(logit/T), gt) over OOF pixels."""
    eps = 1e-6
    p = np.clip(prob.reshape(-1).astype(np.float32), eps, 1 - eps)
    y = gt.reshape(-1).astype(np.float32)
    if len(y) > sub:
        s = np.random.RandomState(0).choice(len(y), sub, replace=False); p, y = p[s], y[s]
    logit = np.log(p / (1 - p))
    best_T, best_nll = 1.0, 1e18
    for T in np.linspace(0.5, 3.0, 26):
        q = 1 / (1 + np.exp(-logit / T)); q = np.clip(q, eps, 1 - eps)
        nll = -(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T


def calibrate(prob, T):
    eps = 1e-6
    p = np.clip(prob.astype(np.float32), eps, 1 - eps)
    return 1 / (1 + np.exp(-(np.log(p / (1 - p))) / T))


def adir(arch, enc, attn, f):
    base = f"{arch}_{enc}{('_'+attn) if attn else ''}"
    return os.path.join(ROOT, f"{base}_fold{f}")


# --------------------------------------------------------------------------- stages
def cmd_train_folds(args):
    train = pairs_from(f"{DATA}/train"); test = pairs_from(f"{DATA}/test")
    aug = load_aug_with_source(args.aug_dir) if args.aug_dir else []
    folds = fold_val_sets(len(train), args.k, args.seed)
    for ai, (arch, enc, attn) in enumerate(BASE):
        for f in range(args.k):
            d = adir(arch, enc, attn, f); os.makedirs(d, exist_ok=True)
            if os.path.exists(os.path.join(d, "test_probs.npy")) and not args.overwrite:
                print(f"[stack] skip {os.path.basename(d)} (done)", flush=True); continue
            val_idx = set(folds[f].tolist())
            tr_idx = [i for i in range(len(train)) if i not in val_idx]
            real_train_src = {src_of_real(train[i]) for i in tr_idx}
            # SOURCE-TAGGED leak-safe synth filter
            synth_f = [(ip, mp) for (ip, mp, sid) in aug if sid in real_train_src]
            tr_pairs = [train[i] for i in tr_idx] + synth_f
            val_pairs = [train[i] for i in folds[f]]               # real val (no aug/synth)
            t0 = time.time()
            model, vbest = train_one(tr_pairs, val_pairs, arch, enc, attn,
                                     args.epochs, fold_seed(args.seed, ai, f))
            np.save(os.path.join(d, "oof_idx.npy"), folds[f])
            np.save(os.path.join(d, "oof_probs.npy"), predict_probs(model, val_pairs))
            np.save(os.path.join(d, "test_probs.npy"), predict_probs(model, test))
            torch.save(model.state_dict(), os.path.join(d, "best.pth"))
            print(f"[stack] {os.path.basename(d)}: {len(tr_idx)} real + {len(synth_f)} synth "
                  f"-> val_IoU={vbest:.4f} ({time.time()-t0:.0f}s)", flush=True)


def cmd_meta(args):
    train = pairs_from(f"{DATA}/train"); gt = gt_masks(train)
    n, na = len(train), len(BASE)
    oof = np.zeros((n, SZ, SZ, na), np.float32)
    temps = []
    for ai, (arch, enc, attn) in enumerate(BASE):
        for f in range(args.k):
            d = adir(arch, enc, attn, f)
            idx = np.load(os.path.join(d, "oof_idx.npy"))
            oof[idx, :, :, ai] = np.load(os.path.join(d, "oof_probs.npy")).astype(np.float32)
        T = fit_temperature(oof[:, :, :, ai], gt)                 # per-arch temperature
        oof[:, :, :, ai] = calibrate(oof[:, :, :, ai], T)
        temps.append(T)
        print(f"[stack] {arch}: temperature T={T:.2f}", flush=True)
    from sklearn.linear_model import LogisticRegression
    X = oof.reshape(-1, na); Y = gt.reshape(-1)
    s = np.random.RandomState(0).choice(len(Y), min(2_000_000, len(Y)), replace=False)
    clf = LogisticRegression(max_iter=500, C=1.0).fit(X[s], Y[s])
    np.save(os.path.join(ROOT, "meta.npy"),
            {"coef": clf.coef_.ravel(), "intercept": float(clf.intercept_[0]),
             "temps": temps, "base": BASE}, allow_pickle=True)
    print(f"[stack] meta weights={clf.coef_.ravel().round(3)} bias={clf.intercept_[0]:.3f} temps={np.round(temps,2)}", flush=True)


def cmd_infer(args):
    test = pairs_from(f"{DATA}/test"); gt = gt_masks(test); na = len(BASE)
    meta = np.load(os.path.join(ROOT, "meta.npy"), allow_pickle=True).item()
    w, b, temps = meta["coef"], meta["intercept"], meta["temps"]
    arch_test = np.zeros((len(test), SZ, SZ, na), np.float32)
    for ai, (arch, enc, attn) in enumerate(BASE):
        acc = np.zeros((len(test), SZ, SZ), np.float32)
        for f in range(args.k):
            acc += np.load(os.path.join(adir(arch, enc, attn, f), "test_probs.npy")).astype(np.float32)
        arch_test[:, :, :, ai] = calibrate(acc / args.k, temps[ai])     # avg folds + calibrate
    singles = {BASE[a][0]: float(np.mean([iou_from_pred(arch_test[i, :, :, a], gt[i]) for i in range(len(test))]))
               for a in range(na)}
    mean_ens = float(np.mean([iou_from_pred(arch_test[i].mean(-1), gt[i]) for i in range(len(test))]))
    stk = 1 / (1 + np.exp(-((arch_test * w).sum(-1) + b)))
    stacked = float(np.mean([iou_from_pred(stk[i], gt[i]) for i in range(len(test))]))
    print("\n=== STACKING RESULTS (test IoU) ===")
    for k, v in sorted(singles.items(), key=lambda x: -x[1]):
        print(f"  single  {k:22} {v:.4f}")
    print(f"  mean-ensemble          {mean_ens:.4f}")
    print(f"  STACKED (meta-learner) {stacked:.4f}")
    json.dump({"singles": singles, "mean_ensemble": mean_ens, "stacked": stacked},
              open(os.path.join(ROOT, "stack_result.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train_folds", "meta", "infer", "all"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aug-dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    if args.cmd in ("train_folds", "all"): cmd_train_folds(args)
    if args.cmd in ("meta", "all"): cmd_meta(args)
    if args.cmd in ("infer", "all"): cmd_infer(args)


if __name__ == "__main__":
    main()
