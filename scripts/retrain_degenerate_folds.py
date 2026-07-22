#!/usr/bin/env python3
"""
Retrain degenerate fold models in the stacking cubes.

A fold model is degenerate when its background probabilities floor well above
zero (OOF frac(p<0.1) collapses toward 0 instead of ~0.85). Thresholded IoU can
still look fine, but the floor skews the per-arch temperature fit and feeds the
meta-learner a distorted column, dragging the stacked score down.

Fix: retrain each flagged (member, fold) with fresh seeds until a health gate
passes (max ATTEMPTS), keep the healthiest attempt, back up the old dir as
*_degenerate_bak, and rewrite oof/test probs + weights. Downstream metas
(stack_kfold meta/infer, meta_sweep, stack_enhanced sweep) are refit by the
caller afterwards.

Training config is identical to the original runs (real-only, same folds,
same hparams); only the seed differs. Run with SEG_DATA=~/scratch/data204.
"""
import json
import os
import sys
import shutil
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stack_kfold as sk
import stack_enhanced as se
from train_segmenter import DATA, pairs_from

OUT = "/home/pthapa/Dreambooth/outputs"
ATTEMPTS = 4
GATE_FRAC = 0.5   # healthy: >=50% of OOF pixels below p=0.1
GATE_VAL = 0.5    # healthy: val IoU at threshold 0.5

# (kind, root, k, member, arch_index, fold)
TARGETS = [
    ("real", f"{OUT}/stack_real",     5,  ("Unet", "tu-convnext_small", "scse"),        0, 0),
    ("real", f"{OUT}/stack_real",     5,  ("UnetPlusPlus", "efficientnet-b4", ""),      3, 0),
    ("real", f"{OUT}/stack_real",     5,  ("UnetPlusPlus", "efficientnet-b4", ""),      3, 1),
    ("real", f"{OUT}/stack_real_k10", 10, ("Unet", "tu-convnext_small", "scse"),        0, 0),
    ("enh",  f"{OUT}/stack_enhanced", 5,  ("Unet", "tu-convnext_small", "scse", True),  2, 3),
]


def health(oof):
    return float((oof.astype(np.float32) < 0.1).mean())


def main():
    train = pairs_from(f"{DATA}/train")
    test = pairs_from(f"{DATA}/test")
    assert len(train) == 204, f"expected 204-era staging root, got {len(train)}"
    report = []
    for kind, root, k, member, ai, f in TARGETS:
        folds = sk.fold_val_sets(len(train), k, 42)
        val_idx = set(folds[f].tolist())
        tr = [train[i] for i in range(len(train)) if i not in val_idx]
        va = [train[i] for i in folds[f]]
        if kind == "real":
            sk.ROOT = root
            arch, enc, attn = member
            d = sk.adir(arch, enc, attn, f)
        else:
            se.ROOT = root
            arch, enc, attn, feats = member
            d = se.adir(arch, enc, attn, feats, f)
        name = os.path.basename(d)
        base_seed = sk.fold_seed(42, ai, f)
        best = None  # (healthy, viou, frac, seed, state, oof, test_probs)
        for a in range(ATTEMPTS):
            seed = base_seed + (a + 1) * 7919
            t0 = time.time()
            if kind == "real":
                model, viou = sk.train_one(tr, va, arch, enc, attn, 0, seed)
                oof = sk.predict_probs(model, va)
                tp = sk.predict_probs(model, test)
            else:
                model, viou = se.train_one(tr, va, arch, enc, attn, feats, seed)
                oof = se.predict_probs(model, va, feats)
                tp = se.predict_probs(model, test, feats)
            frac = health(oof)
            ok = frac >= GATE_FRAC and viou >= GATE_VAL
            print(f"[retrain] {name} attempt {a + 1}/{ATTEMPTS} seed={seed}: "
                  f"val_IoU={viou:.4f} frac(p<0.1)={frac:.3f} "
                  f"{'HEALTHY' if ok else 'degenerate'} ({time.time() - t0:.0f}s)",
                  flush=True)
            cand = (ok, viou, frac, seed,
                    {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()},
                    oof, tp)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand
            del model
            torch.cuda.empty_cache()
            if ok:
                break
        ok, viou, frac, seed, state, oof, tp = best
        bak = d + "_degenerate_bak"
        if not os.path.exists(bak):
            shutil.move(d, bak)
        else:
            shutil.rmtree(d)
        os.makedirs(d)
        np.save(os.path.join(d, "oof_idx.npy"), folds[f])
        np.save(os.path.join(d, "oof_probs.npy"), oof)
        np.save(os.path.join(d, "test_probs.npy"), tp)
        torch.save(state, os.path.join(d, "best.pth"))
        row = {"dir": d, "seed": seed, "val_iou": round(viou, 4),
               "frac_below_0.1": round(frac, 3), "healthy": ok}
        report.append(row)
        print(f"[retrain] wrote {name}: {row}", flush=True)
    json.dump(report, open(f"{OUT}/retrain_degenerate_log.json", "w"), indent=2)
    bad = [r for r in report if not r["healthy"]]
    if bad:
        print(f"[retrain] WARNING: {len(bad)} target(s) never passed the gate: "
              f"{[os.path.basename(r['dir']) for r in bad]}", flush=True)
    print("[retrain] done", flush=True)


if __name__ == "__main__":
    main()
