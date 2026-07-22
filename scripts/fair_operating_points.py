#!/usr/bin/env python3
"""
Fair operating-point comparison on the repaired stacking cubes (CPU only).

For each cube (stack_real K=5, stack_real_k10 K=10, stack_enhanced K=5) give
EVERY method the same leak-free threshold protocol: tune on the OOF stack only
(grid 0.30..0.70 step 0.02, maximise per-image mean IoU), apply unchanged to
test. Methods: each single member (fold-averaged + calibrated), the unweighted
mean ensemble, pixel majority vote (named as a foil in the paper, never scored
until now), and the logistic-regression stack. Also: macro-F1 (per-image mean
and pixel-pooled) for the headline systems, per-image IoU lists, and a Wilcoxon
signed-rank test of stacked-vs-champion per-image IoUs.

Run: SEG_DATA=/home/pthapa/scratch/data204 dl_venv/bin/python scripts/fair_operating_points.py
"""
import json
import os

import numpy as np
from PIL import Image

SZ = 512
OUT = "/home/pthapa/Dreambooth/outputs"
DATA = os.environ.get("SEG_DATA", "/home/pthapa/Dreambooth/data/sandboil_data")

CUBES = {
    "stack_real": (f"{OUT}/stack_real", 5,
                   ["Unet_tu-convnext_small_scse", "Segformer_mit_b2",
                    "FPN_tu-convnext_small", "UnetPlusPlus_efficientnet-b4",
                    "DeepLabV3Plus_efficientnet-b4"]),
    "stack_real_k10": (f"{OUT}/stack_real_k10", 10,
                       ["Unet_tu-convnext_small_scse", "Segformer_mit_b2",
                        "FPN_tu-convnext_small", "UnetPlusPlus_efficientnet-b4",
                        "DeepLabV3Plus_efficientnet-b4"]),
    "stack_enhanced": (f"{OUT}/stack_enhanced", 5,
                       ["Unet_tu-convnext_small_scse", "Unet_tu-convnext_small_texse",
                        "Unet_tu-convnext_small_scse_feats", "Segformer_mit_b2",
                        "FPN_tu-convnext_small"]),
}
CHAMPION = "Unet_tu-convnext_small_scse"


def pairs_from(split_dir):
    import glob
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


def per_image_iou(P, G, thr):
    B = (P > thr)
    inter = (B & (G > 0)).sum((1, 2)).astype(np.float64)
    union = (B | (G > 0)).sum((1, 2)).astype(np.float64)
    return inter / (union + 1e-9)


def miou(P, G, thr):
    return float(per_image_iou(P, G, thr).mean())


def tune_thr(oof, gt):
    best_t, best_v = 0.5, -1.0
    for t in np.arange(0.30, 0.71, 0.02):
        v = miou(oof, gt, t)
        if v > best_v:
            best_v, best_t = v, float(t)
    return best_t, best_v


def macro_f1(P, G, thr):
    """Macro-F1 over {background, boil}: per-image mean and pixel-pooled."""
    B = (P > thr).astype(np.uint8)
    G = (G > 0).astype(np.uint8)

    def f1(pred, gt):
        tp = float((pred & gt).sum()); fp = float((pred & (1 - gt)).sum())
        fn = float(((1 - pred) & gt).sum())
        return 2 * tp / (2 * tp + fp + fn + 1e-9)

    per_img = [(f1(B[i], G[i]) + f1(1 - B[i], 1 - G[i])) / 2 for i in range(len(G))]
    pooled = (f1(B, G) + f1(1 - B, 1 - G)) / 2
    return {"per_image_mean": float(np.mean(per_img)), "pooled": float(pooled)}


def main():
    train = pairs_from(f"{DATA}/train")
    test = pairs_from(f"{DATA}/test")
    assert len(train) == 204, f"need 204-era staging root, got {len(train)}"
    tr_gt, te_gt = gt_masks(train), gt_masks(test)
    report = {}
    for cube_name, (root, k, members) in CUBES.items():
        na = len(members)
        oof = np.zeros((len(train), SZ, SZ, na), np.float32)
        tst = np.zeros((len(test), SZ, SZ, na), np.float32)
        temps = []
        for ai, m in enumerate(members):
            acc = np.zeros((len(test), SZ, SZ), np.float32)
            for f in range(k):
                d = os.path.join(root, f"{m}_fold{f}")
                idx = np.load(os.path.join(d, "oof_idx.npy"))
                oof[idx, :, :, ai] = np.load(os.path.join(d, "oof_probs.npy")).astype(np.float32)
                acc += np.load(os.path.join(d, "test_probs.npy")).astype(np.float32)
            T = fit_temperature(oof[:, :, :, ai], tr_gt)
            oof[:, :, :, ai] = calibrate(oof[:, :, :, ai], T)
            tst[:, :, :, ai] = calibrate(acc / k, T)
            temps.append(T)
        r = {"temps": temps, "methods": {}}

        def add(name, oof_s, test_s):
            thr, oof_v = tune_thr(oof_s, tr_gt)
            r["methods"][name] = {
                "test@0.5": miou(test_s, te_gt, 0.5),
                "oof_thr": thr, "oof_iou@thr": oof_v,
                "test@oof_thr": miou(test_s, te_gt, thr),
                "per_image_iou@oof_thr": per_image_iou(test_s, te_gt, thr).tolist(),
            }
            print(f"[fair] {cube_name:15s} {name:28s} "
                  f"0.5={r['methods'][name]['test@0.5']:.4f}  "
                  f"thr={thr:.2f}  tuned={r['methods'][name]['test@oof_thr']:.4f}", flush=True)
            return r["methods"][name]

        for ai, m in enumerate(members):
            add(f"single:{m}", oof[:, :, :, ai], tst[:, :, :, ai])
        add("mean_ensemble", oof.mean(-1), tst.mean(-1))

        # majority vote at each member's own OOF-tuned threshold (and at 0.5)
        s_thrs = [r["methods"][f"single:{m}"]["oof_thr"] for m in members]
        for tag, thrs in (("majority_vote@0.5", [0.5] * na),
                          ("majority_vote@member_thr", s_thrs)):
            votes_oof = sum((oof[:, :, :, a] > thrs[a]).astype(np.uint8) for a in range(na))
            votes_tst = sum((tst[:, :, :, a] > thrs[a]).astype(np.uint8) for a in range(na))
            need = na // 2 + 1
            r["methods"][tag] = {
                "oof_iou": miou(votes_oof.astype(np.float32), tr_gt, need - 0.5),
                "test_iou": miou(votes_tst.astype(np.float32), te_gt, need - 0.5),
            }
            print(f"[fair] {cube_name:15s} {tag:28s} test={r['methods'][tag]['test_iou']:.4f}", flush=True)

        # logistic-regression stack, same recipe as stack_kfold
        from sklearn.linear_model import LogisticRegression
        X, Y = oof.reshape(-1, na), tr_gt.reshape(-1)
        s = np.random.RandomState(0).choice(len(Y), min(2_000_000, len(Y)), replace=False)
        clf = LogisticRegression(max_iter=500, C=1.0).fit(X[s], Y[s])
        w, b = clf.coef_.ravel(), float(clf.intercept_[0])
        lr_oof = 1 / (1 + np.exp(-((oof * w).sum(-1) + b)))
        lr_tst = 1 / (1 + np.exp(-((tst * w).sum(-1) + b)))
        lr = add("lr_stack", lr_oof, lr_tst)
        r["lr_coef"] = w.tolist(); r["lr_bias"] = b

        # macro-F1 for headline systems at their tuned operating points
        champ = r["methods"][f"single:{CHAMPION}"]
        ch_ai = members.index(CHAMPION)
        r["macro_f1"] = {
            "champion@oof_thr": macro_f1(tst[:, :, :, ch_ai], te_gt, champ["oof_thr"]),
            "mean_ens@oof_thr": macro_f1(tst.mean(-1), te_gt, r["methods"]["mean_ensemble"]["oof_thr"]),
            "lr_stack@oof_thr": macro_f1(lr_tst, te_gt, lr["oof_thr"]),
        }

        # paired significance: stacked vs champion per-image IoU at tuned thresholds
        try:
            from scipy.stats import wilcoxon
            a = np.array(lr["per_image_iou@oof_thr"])
            c = np.array(champ["per_image_iou@oof_thr"])
            stat, p = wilcoxon(a, c)
            r["wilcoxon_lr_vs_champion"] = {"statistic": float(stat), "p_value": float(p),
                                            "median_delta": float(np.median(a - c))}
            print(f"[fair] {cube_name:15s} wilcoxon LR-vs-champ p={p:.4f}", flush=True)
        except Exception as e:  # scipy missing or all-zero diffs
            r["wilcoxon_lr_vs_champion"] = {"error": str(e)}
        report[cube_name] = r

    json.dump(report, open(f"{OUT}/fair_operating_points.json", "w"), indent=1)
    print(f"[fair] wrote {OUT}/fair_operating_points.json", flush=True)


if __name__ == "__main__":
    main()
