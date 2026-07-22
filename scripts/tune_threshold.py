"""OOF threshold tuning (free, no GPU, leak-safe). The binarization cutoff tau
is chosen on the champion's OUT-OF-FOLD predictions (held-out during training),
frozen, then applied to the fold-averaged TEST predictions. This is independent
of stacking/nested-CV: it tunes the single model's probability->mask step, which
currently defaults to 0.5. Usage: python scripts/tune_threshold.py
"""
import numpy as np, importlib.util as u
spec = u.spec_from_file_location("sk", "scripts/stack_kfold.py")
sk = u.module_from_spec(spec); spec.loader.exec_module(sk)
SZ = sk.SZ

train = sk.pairs_from(f"{sk.DATA}/train"); test = sk.pairs_from(f"{sk.DATA}/test")
gtr = sk.gt_masks(train); gte = sk.gt_masks(test)
a, e, at = sk.BASE[0]                                   # champion = Updated SandBoilNet
d = lambda f: f"outputs/stack_real/{a}_{e}{('_'+at) if at else ''}_fold{f}"


def miou(P, G, thr):
    return float(np.mean([sk.iou_from_pred(P[i], G[i], thr) for i in range(len(G))]))


# full-train OOF coverage (each train image predicted by the one fold that held it out)
oof = np.zeros((len(train), SZ, SZ), np.float32)
for f in range(5):
    idx = np.load(d(f) + "/oof_idx.npy")
    oof[idx] = np.load(d(f) + "/oof_probs.npy").astype(np.float32)
# fold-averaged test prediction (the standard champion test output)
te = np.mean([np.load(d(f) + "/test_probs.npy").astype(np.float32) for f in range(5)], 0)

ths = np.round(np.arange(0.20, 0.81, 0.02), 2)
oof_curve = [(float(t), miou(oof, gtr, float(t))) for t in ths]
tstar = max(oof_curve, key=lambda x: x[1])[0]

iou_half_oof = miou(oof, gtr, 0.5)
iou_star_oof = miou(oof, gtr, tstar)
iou_half_te = miou(te, gte, 0.5)
iou_star_te = miou(te, gte, tstar)

print("=== OOF THRESHOLD TUNING (champion, single model) ===")
print(f"  OOF IoU @0.5            {iou_half_oof:.4f}")
print(f"  OOF-optimal threshold  tau* = {tstar:.2f}  (OOF IoU {iou_star_oof:.4f})")
print(f"  TEST IoU @0.5          {iou_half_te:.4f}   <- canonical champion (sanity ~0.654)")
print(f"  TEST IoU @tau*         {iou_star_te:.4f}")
print(f"  delta                  {iou_star_te - iou_half_te:+.4f}")
print("  OOF curve:", " ".join(f"{t:.2f}:{v:.3f}" for t, v in oof_curve))
