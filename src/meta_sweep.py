#!/usr/bin/env python3
"""
Meta-learner sweep over a stack_kfold OOF cube (works for K=5 and K=10).

Reproduces the Table `meta_compare` protocol of paper 2 and generalises it to
any STACK_ROOT produced by scripts/stack_kfold.py:

  OOF cube -> per-arch temperature calibration (identical to stack_kfold)
  -> fit each of 8 per-pixel meta-learners on a fixed-seed pixel subsample
  -> evaluate per-image test IoU using the calibrated, fold-averaged
     test probabilities (identical to stack_kfold cmd_infer).

The cubes in outputs/stack_real{,_k10} were computed on the 204-image train
set; five images were later curated out of data/sandboil_data/train, so pass
SEG_DATA pointing at a 204-image reconstruction (see --data) or the indices
will misalign.  A built-in check refits the logistic-regression combiner and
compares its coefficients against the stored meta.npy: if they match, the
cube/GT alignment is proven.

Run (CPU only, no GPU needed):
  SEG_DATA=<204-image data root> /home/pthapa/dl_venv/bin/python \
      scripts/meta_sweep.py --root outputs/stack_real     --k 5
  SEG_DATA=<204-image data root> /home/pthapa/dl_venv/bin/python \
      scripts/meta_sweep.py --root outputs/stack_real_k10 --k 10
"""
import argparse
import glob
import json
import os
import time

import numpy as np
from PIL import Image

SZ = 512
BASE = [
    ("Unet", "tu-convnext_small", "scse"),
    ("Segformer", "mit_b2", ""),
    ("FPN", "tu-convnext_small", ""),
    ("UnetPlusPlus", "efficientnet-b4", ""),
    ("DeepLabV3Plus", "efficientnet-b4", ""),
]


# ---------------------------------------------------------------- data (torch-free)
def pairs_from(split_dir, img_glob="images/*", mask_dir="masks", mask_ext=".png"):
    out = []
    for ip in sorted(glob.glob(os.path.join(split_dir, img_glob))):
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(split_dir, mask_dir, stem + mask_ext)
        if os.path.exists(mp):
            out.append((ip, mp))
    return out


def gt_masks(pairs):
    g = np.zeros((len(pairs), SZ, SZ), np.uint8)
    for i, (_ip, mp) in enumerate(pairs):
        m = np.array(Image.open(mp).convert("L").resize((SZ, SZ), Image.NEAREST)) > 127
        g[i] = m.astype(np.uint8)
    return g


# ------------------------------------------------- calibration (verbatim stack_kfold)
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
        q = 1 / (1 + np.exp(-logit / T))
        q = np.clip(q, eps, 1 - eps)
        nll = -(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T


def calibrate(prob, T):
    eps = 1e-6
    p = np.clip(prob.astype(np.float32), eps, 1 - eps)
    return 1 / (1 + np.exp(-(np.log(p / (1 - p))) / T))


def iou_from_pred(prob, gt, thr=0.5):
    p = (prob > thr).astype(np.uint8)
    return (p & gt).sum() / ((p | gt).sum() + 1e-9)


def adir(root, arch, enc, attn, f):
    base = f"{arch}_{enc}{('_' + attn) if attn else ''}"
    return os.path.join(root, f"{base}_fold{f}")


# ---------------------------------------------------------------------- cube loading
def load_cubes(root, k, train_gt, n_test):
    n = len(train_gt)
    na = len(BASE)
    oof = np.zeros((n, SZ, SZ, na), np.float32)
    arch_test = np.zeros((n_test, SZ, SZ, na), np.float32)
    temps = []
    for ai, (arch, enc, attn) in enumerate(BASE):
        acc = np.zeros((n_test, SZ, SZ), np.float32)
        for f in range(k):
            d = adir(root, arch, enc, attn, f)
            idx = np.load(os.path.join(d, "oof_idx.npy"))
            oof[idx, :, :, ai] = np.load(os.path.join(d, "oof_probs.npy")).astype(np.float32)
            acc += np.load(os.path.join(d, "test_probs.npy")).astype(np.float32)
        T = fit_temperature(oof[:, :, :, ai], train_gt)
        oof[:, :, :, ai] = calibrate(oof[:, :, :, ai], T)
        arch_test[:, :, :, ai] = calibrate(acc / k, T)
        temps.append(T)
        print(f"[sweep] {arch:16s} T={T:.2f}", flush=True)
    return oof, arch_test, temps


# ------------------------------------------------------------------- learner zoo
def learner_zoo(seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC, LinearSVC
    from xgboost import XGBClassifier

    return {
        # name: (constructor, n_fit_pixels, uses_decision_function)
        "logistic_regression": (lambda: LogisticRegression(max_iter=500, C=1.0), 2_000_000, False),
        "mlp": (lambda: MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200,
                                      early_stopping=True, random_state=seed), 1_000_000, False),
        "linear_svm": (lambda: LinearSVC(C=1.0), 2_000_000, True),
        "svm_rbf": (lambda: SVC(kernel="rbf", C=1.0), 15_000, True),
        "svm_poly": (lambda: SVC(kernel="poly", degree=3, C=1.0), 15_000, True),
        "random_forest": (lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                         random_state=seed), 1_000_000, False),
        "hist_gradient_boosting": (lambda: HistGradientBoostingClassifier(random_state=seed),
                                   2_000_000, False),
        "xgboost": (lambda: XGBClassifier(n_estimators=300, tree_method="hist",
                                          device=os.environ.get("XGB_DEVICE", "cpu"),
                                          n_jobs=-1, random_state=seed,
                                          eval_metric="logloss"), 2_000_000, False),
    }


def predict_scores(clf, Xt, uses_decision, chunk=2_000_000):
    """Chunked scoring -> flat float32 score/probability array."""
    out = np.zeros(len(Xt), np.float32)
    for a in range(0, len(Xt), chunk):
        b = min(a + chunk, len(Xt))
        if uses_decision:
            out[a:b] = clf.decision_function(Xt[a:b])
        else:
            out[a:b] = clf.predict_proba(Xt[a:b])[:, 1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--data", default=os.environ.get("SEG_DATA",
                    "/home/pthapa/Dreambooth/data/sandboil_data"))
    ap.add_argument("--only", default="", help="comma list of learner names (default: all)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    train = pairs_from(os.path.join(args.data, "train"))
    test = pairs_from(os.path.join(args.data, "test"))
    print(f"[sweep] {len(train)} train / {len(test)} test pairs from {args.data}", flush=True)
    train_gt, test_gt = gt_masks(train), gt_masks(test)

    oof, arch_test, temps = load_cubes(args.root, args.k, train_gt, len(test))

    # ------- alignment proof: refit LR with the stack_kfold recipe, compare meta.npy
    from sklearn.linear_model import LogisticRegression
    X, Y = oof.reshape(-1, len(BASE)), train_gt.reshape(-1)
    s = np.random.RandomState(0).choice(len(Y), min(2_000_000, len(Y)), replace=False)
    lr_check = LogisticRegression(max_iter=500, C=1.0).fit(X[s], Y[s])
    stored = np.load(os.path.join(args.root, "meta.npy"), allow_pickle=True).item()
    print(f"[sweep] LR refit  coef={lr_check.coef_.ravel().round(3)}")
    print(f"[sweep] stored    coef={np.asarray(stored['coef']).round(3)}  "
          f"temps stored={np.round(stored['temps'],2)} refit={np.round(temps,2)}", flush=True)

    # ------------------------------------------------ anchors: best single + mean ens
    singles = {BASE[a][0]: float(np.mean([iou_from_pred(arch_test[i, :, :, a], test_gt[i])
                                          for i in range(len(test))]))
               for a in range(len(BASE))}
    mean_ens = float(np.mean([iou_from_pred(arch_test[i].mean(-1), test_gt[i])
                              for i in range(len(test))]))

    Xt = arch_test.reshape(-1, len(BASE))
    results = {}
    zoo = learner_zoo()
    wanted = [w for w in args.only.split(",") if w] or list(zoo)
    for name in wanted:
        ctor, n_fit, uses_dec = zoo[name]
        t0 = time.time()
        rs = np.random.RandomState(0)
        idx = rs.choice(len(Y), min(n_fit, len(Y)), replace=False)
        clf = ctor().fit(X[idx], Y[idx])
        thr = 0.0 if uses_dec else 0.5
        scores = predict_scores(clf, Xt, uses_dec).reshape(len(test), SZ, SZ)
        iou = float(np.mean([iou_from_pred(scores[i], test_gt[i], thr=thr)
                             for i in range(len(test))]))
        results[name] = iou
        print(f"[sweep] {name:24s} fit={n_fit:>9,}px  test IoU={iou:.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    out = {"root": args.root, "k": args.k, "temps": temps,
           "best_single": singles, "mean_ensemble": mean_ens, "meta_learners": results}
    op = args.out or os.path.join(args.root, "meta_sweep.json")
    json.dump(out, open(op, "w"), indent=2)
    print(f"\n=== {args.root} (K={args.k}) ===")
    print(f"  best single   {max(singles.values()):.4f}   mean-ens {mean_ens:.4f}")
    for n_, v in sorted(results.items(), key=lambda x: -x[1]):
        print(f"  {n_:24s} {v:.4f}")
    print(f"[sweep] wrote {op}", flush=True)


if __name__ == "__main__":
    main()
