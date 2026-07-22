#!/usr/bin/env python3
"""
Definitive multi-metric evaluator for the paper-2 stacking matrix.

Step 1 (protocol proof): rebuild the pre-repair champion from the
*_degenerate_bak fold dirs and test which metric protocol reproduces the
published row (0.654 / 0.818 / 0.825 / 0.962 / 0.902): per-image-mean vs
pixel-pooled for each column.
Step 2: evaluate every matrix cell on the repaired stack_real and the
(healthy) stack_synth cubes under the pinned protocol, at threshold 0.5
and at the leak-free OOF-tuned threshold.

Writes outputs/stack_matrix_metrics.json.
Run: SEG_DATA=~/scratch/data204 dl_venv/bin/python scripts/stack_matrix_metrics.py
"""
import glob
import json
import os

import numpy as np
from PIL import Image

SZ = 512
OUT = "/home/pthapa/Dreambooth/outputs"
DATA = os.environ.get("SEG_DATA", "/home/pthapa/Dreambooth/data/sandboil_data")
MEMBERS = ["Unet_tu-convnext_small_scse", "Segformer_mit_b2", "FPN_tu-convnext_small",
           "UnetPlusPlus_efficientnet-b4", "DeepLabV3Plus_efficientnet-b4"]
CHAMP = 0
REPLACED = {"Unet_tu-convnext_small_scse_fold0", "UnetPlusPlus_efficientnet-b4_fold0",
            "UnetPlusPlus_efficientnet-b4_fold1"}


def pairs_from(split_dir):
    out = []
    for ip in sorted(glob.glob(os.path.join(split_dir, "images/*"))):
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(split_dir, "masks", stem + ".png")
        if os.path.exists(mp):
            out.append((ip, mp))
    return out


def gt_masks(pairs):
    g = np.zeros((len(pairs), SZ, SZ), np.uint8)
    for i, (_ip, mp) in enumerate(pairs):
        m = np.array(Image.open(mp).convert("L").resize((SZ, SZ), Image.NEAREST)) > 127
        g[i] = m.astype(np.uint8)
    return g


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


def metrics_all(P, G, thr):
    """Both protocols for all five columns."""
    B = (P > thr).astype(np.uint8)
    G = (G > 0).astype(np.uint8)
    eps = 1e-9
    tp = (B & G).sum((1, 2)).astype(np.float64)
    fp = (B & (1 - G)).sum((1, 2)).astype(np.float64)
    fn = ((1 - B) & G).sum((1, 2)).astype(np.float64)
    tn = ((1 - B) & (1 - G)).sum((1, 2)).astype(np.float64)

    def block(TP, FP, FN, TN):
        iou = TP / (TP + FP + FN + eps)
        dice = 2 * TP / (2 * TP + FP + FN + eps)
        iou_bg = TN / (TN + FP + FN + eps)
        miou = (iou + iou_bg) / 2
        binacc = (TP + TN) / (TP + FP + FN + TN + eps)
        rec = TP / (TP + FN + eps)
        spec = TN / (TN + FP + eps)
        return {"iou": iou, "dice": dice, "miou": miou, "binacc": binacc,
                "balacc": 0.5 * (rec + spec)}

    per = block(tp, fp, fn, tn)
    per = {k: float(np.mean(v)) for k, v in per.items()}
    pooled = block(tp.sum(), fp.sum(), fn.sum(), tn.sum())
    pooled = {k: float(v) for k, v in pooled.items()}
    return {"per_image": per, "pooled": pooled}


def miou_thr(P, G, thr):
    B = (P > thr)
    inter = (B & (G > 0)).sum((1, 2)).astype(np.float64)
    union = (B | (G > 0)).sum((1, 2)).astype(np.float64)
    return float((inter / (union + 1e-9)).mean())


def tune_thr(oof, gt):
    best_t, best_v = 0.5, -1.0
    for t in np.arange(0.30, 0.71, 0.02):
        v = miou_thr(oof, gt, t)
        if v > best_v:
            best_v, best_t = v, float(t)
    return best_t


def load_cube(root, k, tr_gt, n_test, use_bak=False):
    oof = np.zeros((len(tr_gt), SZ, SZ, len(MEMBERS)), np.float32)
    tst = np.zeros((n_test, SZ, SZ, len(MEMBERS)), np.float32)
    temps = []
    for ai, m in enumerate(MEMBERS):
        acc = np.zeros((n_test, SZ, SZ), np.float32)
        for f in range(k):
            base = f"{m}_fold{f}"
            d = os.path.join(root, base)
            if use_bak and base in REPLACED:
                d = d + "_degenerate_bak"
            idx = np.load(os.path.join(d, "oof_idx.npy"))
            oof[idx, :, :, ai] = np.load(os.path.join(d, "oof_probs.npy")).astype(np.float32)
            acc += np.load(os.path.join(d, "test_probs.npy")).astype(np.float32)
        T = fit_temperature(oof[:, :, :, ai], tr_gt)
        oof[:, :, :, ai] = calibrate(oof[:, :, :, ai], T)
        tst[:, :, :, ai] = calibrate(acc / k, T)
        temps.append(T)
    return oof, tst, temps


def lr_stack(oof, tst, tr_gt):
    from sklearn.linear_model import LogisticRegression
    na = oof.shape[-1]
    X, Y = oof.reshape(-1, na), tr_gt.reshape(-1)
    s = np.random.RandomState(0).choice(len(Y), min(2_000_000, len(Y)), replace=False)
    clf = LogisticRegression(max_iter=500, C=1.0).fit(X[s], Y[s])
    w, b = clf.coef_.ravel(), float(clf.intercept_[0])
    return (1 / (1 + np.exp(-((oof * w).sum(-1) + b))),
            1 / (1 + np.exp(-((tst * w).sum(-1) + b))))


def main():
    train = pairs_from(f"{DATA}/train")
    test = pairs_from(f"{DATA}/test")
    assert len(train) == 204
    tr_gt, te_gt = gt_masks(train), gt_masks(test)
    report = {}

    # ---- step 1: protocol proof on the pre-repair cube --------------------
    oof, tst, temps = load_cube(f"{OUT}/stack_real", 5, tr_gt, len(test), use_bak=True)
    m = metrics_all(tst[:, :, :, CHAMP], te_gt, 0.5)
    report["protocol_proof"] = {
        "buggy_champion_temps": temps,
        "published_row": [0.654, 0.818, 0.825, 0.962, 0.902],
        "per_image": m["per_image"], "pooled": m["pooled"],
    }
    print(f"[matrix] BUGGY champ temps={np.round(temps,2)}")
    print(f"[matrix] per-image: {({k: round(v,3) for k, v in m['per_image'].items()})}")
    print(f"[matrix] pooled   : {({k: round(v,3) for k, v in m['pooled'].items()})}", flush=True)

    # ---- step 2: repaired matrices ---------------------------------------
    for cube, root in (("real", f"{OUT}/stack_real"), ("synth", f"{OUT}/stack_synth")):
        oof, tst, temps = load_cube(root, 5, tr_gt, len(test))
        lo, lt = lr_stack(oof, tst, tr_gt)
        systems = {
            "champion": (oof[:, :, :, CHAMP], tst[:, :, :, CHAMP]),
            "mean_ensemble": (oof.mean(-1), tst.mean(-1)),
            "lr_stack": (lo, lt),
        }
        rows = {"temps": temps, "systems": {}}
        for name, (o, t) in systems.items():
            thr = tune_thr(o, tr_gt)
            rows["systems"][name] = {
                "at_0.5": metrics_all(t, te_gt, 0.5),
                "oof_thr": thr,
                "at_oof_thr": metrics_all(t, te_gt, thr),
            }
            a, b = rows["systems"][name]["at_0.5"], rows["systems"][name]["at_oof_thr"]
            print(f"[matrix] {cube:5s} {name:14s} 0.5: IoU={a['per_image']['iou']:.4f} "
                  f"Dice(pool)={a['pooled']['dice']:.3f} | thr={thr:.2f}: "
                  f"IoU={b['per_image']['iou']:.4f} Dice(pool)={b['pooled']['dice']:.3f}", flush=True)
        report[cube] = rows

    json.dump(report, open(f"{OUT}/stack_matrix_metrics.json", "w"), indent=1)
    print(f"[matrix] wrote {OUT}/stack_matrix_metrics.json", flush=True)


if __name__ == "__main__":
    main()
