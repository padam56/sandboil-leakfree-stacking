#!/usr/bin/env python3
"""
Reproducibility grid for the paper-2 meta-learner table (tab:meta_compare).

The LR row reproduces exactly with the stack_kfold recipe, but the original
script for the other 7 combiners was never saved, and a first-guess MLP config
scores 0.5765 vs the paper's 0.639.  This grid searches plausible ad-hoc
configurations (sklearn defaults, hidden sizes, subsample sizes, balanced vs
random pixel sampling) for the MLP and LinearSVC rows, on the K=5 cube.
Any config landing within +-0.005 of the published number is re-evaluated on
the K=10 cube as the honest 10-fold counterpart.

CPU-only.  SEG_DATA must point at the 204-image reconstruction.
"""
import json
import os
import time

import numpy as np

from meta_sweep import (BASE, SZ, gt_masks, iou_from_pred, load_cubes,
                        pairs_from, predict_scores)

PAPER = {"mlp": 0.639, "linear_svm": 0.621}


def subsample(Y, n, mode, seed=0):
    rs = np.random.RandomState(seed)
    if mode == "random":
        return rs.choice(len(Y), min(n, len(Y)), replace=False)
    pos = np.where(Y == 1)[0]
    neg = np.where(Y == 0)[0]
    h = n // 2
    return np.concatenate([rs.choice(pos, min(h, len(pos)), replace=False),
                           rs.choice(neg, min(h, len(neg)), replace=False)])


def grid():
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import LinearSVC
    G = []
    # --- MLP family: sklearn defaults are the most likely "ad hoc" choice ---
    G.append(("mlp_default_h100", "mlp", lambda: MLPClassifier(random_state=0), 1_000_000, "random", False))
    G.append(("mlp_default_h100_bal", "mlp", lambda: MLPClassifier(random_state=0), 1_000_000, "balanced", False))
    G.append(("mlp_default_h100_4M", "mlp", lambda: MLPClassifier(random_state=0), 4_000_000, "random", False))
    G.append(("mlp_h16", "mlp", lambda: MLPClassifier((16,), random_state=0), 1_000_000, "random", False))
    G.append(("mlp_h32x16", "mlp", lambda: MLPClassifier((32, 16), random_state=0), 1_000_000, "random", False))
    G.append(("mlp_h32x16_bal", "mlp", lambda: MLPClassifier((32, 16), random_state=0), 1_000_000, "balanced", False))
    G.append(("mlp_h64x32", "mlp", lambda: MLPClassifier((64, 32), random_state=0), 1_000_000, "random", False))
    G.append(("mlp_h100_es", "mlp", lambda: MLPClassifier(early_stopping=True, random_state=0), 1_000_000, "random", False))
    # --- LinearSVC family ---
    for C in (0.01, 0.1, 1.0, 10.0):
        G.append((f"linsvc_C{C}", "linear_svm", lambda C=C: LinearSVC(C=C), 2_000_000, "random", True))
    G.append(("linsvc_C1_bal", "linear_svm", lambda: LinearSVC(C=1.0), 2_000_000, "balanced", True))
    return G


def run_root(root, k, configs, train_gt, test_gt, n_test):
    oof, arch_test, _ = load_cubes(root, k, train_gt, n_test)
    X, Y = oof.reshape(-1, len(BASE)), train_gt.reshape(-1)
    Xt = arch_test.reshape(-1, len(BASE))
    out = {}
    for name, fam, ctor, n_fit, mode, uses_dec in configs:
        t0 = time.time()
        idx = subsample(Y, n_fit, mode)
        clf = ctor().fit(X[idx], Y[idx])
        thr = 0.0 if uses_dec else 0.5
        sc = predict_scores(clf, Xt, uses_dec).reshape(n_test, SZ, SZ)
        iou = float(np.mean([iou_from_pred(sc[i], test_gt[i], thr=thr) for i in range(n_test)]))
        out[name] = {"family": fam, "iou": iou, "n_fit": n_fit, "sampling": mode}
        gap = iou - PAPER[fam]
        print(f"[grid {os.path.basename(root)}] {name:22s} IoU={iou:.4f} "
              f"(paper {PAPER[fam]:.3f}, gap {gap:+.4f}) ({time.time()-t0:.0f}s)", flush=True)
    return out


def main():
    data = os.environ.get("SEG_DATA", "/home/pthapa/scratch/data204")
    train = pairs_from(os.path.join(data, "train"))
    test = pairs_from(os.path.join(data, "test"))
    train_gt, test_gt = gt_masks(train), gt_masks(test)
    print(f"[grid] {len(train)} train / {len(test)} test", flush=True)

    cfgs = grid()
    res5 = run_root("outputs/stack_real", 5, cfgs, train_gt, test_gt, len(test))

    # near-matching configs get the honest K=10 counterpart
    matched = [c for c in cfgs if abs(res5[c[0]]["iou"] - PAPER[c[1]]) <= 0.005]
    print(f"[grid] {len(matched)} config(s) within +-0.005 of the paper -> K=10 re-eval", flush=True)
    res10 = run_root("outputs/stack_real_k10", 10, matched, train_gt, test_gt, len(test)) if matched else {}

    out = {"k5": res5, "k10_for_matched": res10, "paper_targets": PAPER}
    json.dump(out, open("outputs/stack_real/meta_grid.json", "w"), indent=2)
    print("[grid] wrote outputs/stack_real/meta_grid.json", flush=True)


if __name__ == "__main__":
    main()
