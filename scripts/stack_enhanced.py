#!/usr/bin/env python3
"""
Enhanced-member cross-validated stacking (option C): raise the ensemble
ceiling by replacing the two weakest vanilla families with the two
texture-enhanced champion variants found by the paper's ablations.

Members (REAL-ONLY training, identical 204-era folds/seed as stack_real):
  1. Unet / tu-convnext_small / scse            (champion, reused from stack_real)
  2. Unet / tu-convnext_small / texse           (Texture-SE, NEW)
  3. Unet / tu-convnext_small / scse + feats    (feature infusion, 6-ch, NEW)
  4. Segformer / mit_b2                          (reused)
  5. FPN / tu-convnext_small                     (reused)

Stages: train_folds -> meta -> infer -> sweep  (or `all`).  The sweep fits
8 per-pixel combiners on the OOF cube and reports test IoU at threshold
0.5 AND at an OOF-tuned threshold (tuned on the train-side OOF stack only,
never on test), so every number stays leak-free.

Run inside sbatch with SEG_DATA=/home/pthapa/scratch/data204.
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

ROOT = os.environ.get("STACK_ROOT", "/home/pthapa/Dreambooth/outputs/stack_enhanced")

# (arch, encoder, attn, feats)
BASE = [
    ("Unet", "tu-convnext_small", "scse", False),
    ("Unet", "tu-convnext_small", "texse", False),
    ("Unet", "tu-convnext_small", "scse", True),
    ("Segformer", "mit_b2", "", False),
    ("FPN", "tu-convnext_small", "", False),
]


def member_name(arch, enc, attn, feats):
    return f"{arch}_{enc}{('_' + attn) if attn else ''}{'_feats' if feats else ''}"


def adir(arch, enc, attn, feats, f):
    return os.path.join(ROOT, f"{member_name(arch, enc, attn, feats)}_fold{f}")


def fold_val_sets(n, k, seed=42):
    idx = np.random.RandomState(seed).permutation(n)
    return [np.sort(idx[i::k]) for i in range(k)]


def fold_seed(base, ai, f):
    return int(base + ai * 1000 + f)


def make_loader(pairs, feats, train):
    return DataLoader(SegDS(pairs, transforms(train, tail=not feats), feats=feats),
                      batch_size=8, shuffle=train, num_workers=4,
                      pin_memory=True, drop_last=train)


def train_one(tr_pairs, val_pairs, arch, enc, attn, feats, seed, patience=12):
    hp = hparams_for(arch, enc)
    lr, bs, epochs = hp["lr"], hp["bs"], hp["epochs"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(arch, enc, attn, in_channels=6 if feats else 3).to(DEV)
    dl = DataLoader(SegDS(tr_pairs, transforms(True, tail=not feats), feats=feats),
                    batch_size=bs, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True)
    va = DataLoader(SegDS(val_pairs, transforms(False, tail=not feats), feats=feats),
                    batch_size=bs, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dice = smp.losses.DiceLoss(mode="binary")
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler()

    def val_iou():
        model.eval()
        TP = FP = FN = 0
        with torch.no_grad():
            for x, y in va:
                x = x.to(DEV)
                y = y.to(DEV).long()
                p = (torch.sigmoid(model(x)) > 0.5).long()
                tp, fp, fn, tn = smp.metrics.get_stats(p, y, mode="binary")
                TP += tp.sum(); FP += fp.sum(); FN += fn.sum()
        return (TP / (TP + FP + FN + 1e-9)).item()

    best, best_state, since = -1, None, 0
    for ep in range(epochs):
        model.train()
        for x, y in dl:
            x = x.to(DEV)
            y = y.to(DEV)
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = dice(logits, y) + bce(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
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
def predict_probs(model, pairs, feats):
    model.eval()
    dl = make_loader(pairs, feats, train=False)
    out = []
    for x, _y in dl:
        p = torch.sigmoid(model(x.to(DEV)))[:, 0].cpu().numpy().astype(np.float16)
        out.append(p)
    return np.concatenate(out, 0)


def gt_masks(pairs):
    from PIL import Image
    g = np.zeros((len(pairs), SZ, SZ), np.uint8)
    for i, (_ip, mp) in enumerate(pairs):
        m = np.array(Image.open(mp).convert("L").resize((SZ, SZ), Image.NEAREST)) > 127
        g[i] = m.astype(np.uint8)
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
        s = np.random.RandomState(0).choice(len(y), sub, replace=False)
        p, y = p[s], y[s]
    logit = np.log(p / (1 - p))
    best_T, best_nll = 1.0, 1e18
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


# ------------------------------------------------------------------ stages
def cmd_train_folds(args):
    train = pairs_from(f"{DATA}/train")
    test = pairs_from(f"{DATA}/test")
    assert len(train) == 204, f"expected the 204-era staging root, got {len(train)} train pairs"
    folds = fold_val_sets(len(train), args.k, args.seed)
    for ai, (arch, enc, attn, feats) in enumerate(BASE):
        for f in range(args.k):
            d = adir(arch, enc, attn, feats, f)
            os.makedirs(d, exist_ok=True)
            if os.path.exists(os.path.join(d, "test_probs.npy")) and not args.overwrite:
                print(f"[enh] skip {os.path.basename(d)} (done)", flush=True)
                continue
            val_idx = set(folds[f].tolist())
            tr_pairs = [train[i] for i in range(len(train)) if i not in val_idx]
            val_pairs = [train[i] for i in folds[f]]
            t0 = time.time()
            model, vbest = train_one(tr_pairs, val_pairs, arch, enc, attn, feats,
                                     fold_seed(args.seed, ai, f))
            np.save(os.path.join(d, "oof_idx.npy"), folds[f])
            np.save(os.path.join(d, "oof_probs.npy"), predict_probs(model, val_pairs, feats))
            np.save(os.path.join(d, "test_probs.npy"), predict_probs(model, test, feats))
            torch.save(model.state_dict(), os.path.join(d, "best.pth"))
            del model
            torch.cuda.empty_cache()
            print(f"[enh] {os.path.basename(d)}: val_IoU={vbest:.4f} ({time.time()-t0:.0f}s)", flush=True)


def load_cubes(k, train_gt, n_test):
    n, na = len(train_gt), len(BASE)
    oof = np.zeros((n, SZ, SZ, na), np.float32)
    arch_test = np.zeros((n_test, SZ, SZ, na), np.float32)
    temps = []
    for ai, (arch, enc, attn, feats) in enumerate(BASE):
        acc = np.zeros((n_test, SZ, SZ), np.float32)
        for f in range(k):
            d = adir(arch, enc, attn, feats, f)
            idx = np.load(os.path.join(d, "oof_idx.npy"))
            oof[idx, :, :, ai] = np.load(os.path.join(d, "oof_probs.npy")).astype(np.float32)
            acc += np.load(os.path.join(d, "test_probs.npy")).astype(np.float32)
        T = fit_temperature(oof[:, :, :, ai], train_gt)
        oof[:, :, :, ai] = calibrate(oof[:, :, :, ai], T)
        arch_test[:, :, :, ai] = calibrate(acc / k, T)
        temps.append(T)
        print(f"[enh] {member_name(arch, enc, attn, feats):40s} T={T:.2f}", flush=True)
    return oof, arch_test, temps


def oof_tuned_threshold(oof_scores, train_gt):
    """Pick the per-image-mean-IoU-maximising threshold on the OOF stack ONLY."""
    best_t, best_v = 0.5, -1
    for t in np.arange(0.30, 0.71, 0.02):
        v = miou(oof_scores, train_gt, thr=t)
        if v > best_v:
            best_v, best_t = v, float(t)
    return best_t, best_v


def cmd_sweep(args):
    train = pairs_from(f"{DATA}/train")
    test = pairs_from(f"{DATA}/test")
    train_gt, test_gt = gt_masks(train), gt_masks(test)
    oof, arch_test, temps = load_cubes(args.k, train_gt, len(test))

    singles = {member_name(*m): miou(arch_test[:, :, :, a], test_gt)
               for a, m in enumerate(BASE)}
    mean_ens = miou(arch_test.mean(-1), test_gt)
    print(f"[enh] singles: { {k: round(v,4) for k, v in singles.items()} }")
    print(f"[enh] mean ensemble: {mean_ens:.4f}", flush=True)

    X, Y = oof.reshape(-1, len(BASE)), train_gt.reshape(-1)
    Xt = arch_test.reshape(-1, len(BASE))
    rs = np.random.RandomState(0)

    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC, LinearSVC
    from xgboost import XGBClassifier
    zoo = {
        "logistic_regression": (lambda: LogisticRegression(max_iter=500, C=1.0), 2_000_000, False),
        "mlp": (lambda: MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200,
                                      early_stopping=True, random_state=0), 1_000_000, False),
        "linear_svm": (lambda: LinearSVC(C=1.0), 2_000_000, True),
        "svm_rbf": (lambda: SVC(kernel="rbf", C=1.0), 15_000, True),
        "random_forest": (lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                         random_state=0), 1_000_000, False),
        "hist_gradient_boosting": (lambda: HistGradientBoostingClassifier(random_state=0),
                                   2_000_000, False),
        "xgboost": (lambda: XGBClassifier(n_estimators=300, tree_method="hist",
                                          n_jobs=-1, random_state=0,
                                          eval_metric="logloss"), 2_000_000, False),
    }
    results = {}
    n_img_tr = len(train_gt)
    for name, (ctor, n_fit, uses_dec) in zoo.items():
        t0 = time.time()
        idx = rs.choice(len(Y), min(n_fit, len(Y)), replace=False)
        clf = ctor().fit(X[idx], Y[idx])
        score = clf.decision_function if uses_dec else (lambda a: clf.predict_proba(a)[:, 1])
        # OOF stack scores (train side) for leak-free threshold tuning
        oof_s = np.zeros(len(X), np.float32)
        for a in range(0, len(X), 2_000_000):
            oof_s[a:a + 2_000_000] = score(X[a:a + 2_000_000])
        oof_s = oof_s.reshape(n_img_tr, SZ, SZ)
        base_thr = 0.0 if uses_dec else 0.5
        thr, oof_v = oof_tuned_threshold(oof_s, train_gt)
        test_s = np.zeros(len(Xt), np.float32)
        for a in range(0, len(Xt), 2_000_000):
            test_s[a:a + 2_000_000] = score(Xt[a:a + 2_000_000])
        test_s = test_s.reshape(len(test_gt), SZ, SZ)
        r = {"test_iou@default": miou(test_s, test_gt, thr=base_thr),
             "oof_thr": thr, "oof_iou@thr": oof_v,
             "test_iou@oof_thr": miou(test_s, test_gt, thr=thr)}
        results[name] = r
        print(f"[enh] {name:24s} default={r['test_iou@default']:.4f}  "
              f"oof-thr={thr:.2f}  test@thr={r['test_iou@oof_thr']:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    out = {"members": [member_name(*m) for m in BASE], "temps": temps,
           "singles": singles, "mean_ensemble": mean_ens, "combiners": results}
    json.dump(out, open(os.path.join(ROOT, "enhanced_sweep.json"), "w"), indent=2)
    print(f"[enh] wrote {ROOT}/enhanced_sweep.json", flush=True)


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
