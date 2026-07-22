"""Nested cross-validated stacking -- the principled fix for the OOF/test
mis-ranking. The meta-learner is trained on FOLD-AVERAGED predictions (matching
test time) instead of single-fold out-of-fold predictions.

For each outer fold f_o (held out as meta-evaluation), an inner K-fold CV on the
remaining data trains K_in models per architecture; their AVERAGE prediction on
f_o is the meta-training feature for those images. The final test prediction
reuses the existing 5-fold-on-all-data fold-averaged probabilities
(outputs/stack_real). Usage: python scripts/nested_stack.py [K_out] [K_in]
"""
import os, sys, json, time
import numpy as np
import importlib.util as u

spec = u.spec_from_file_location("sk", "scripts/stack_kfold.py")
sk = u.module_from_spec(spec); spec.loader.exec_module(sk)
SZ, BASE, na = sk.SZ, sk.BASE, len(sk.BASE)
K_out = int(sys.argv[1]) if len(sys.argv) > 1 else 5
K_in = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SEED = 42

train = sk.pairs_from(f"{sk.DATA}/train"); test = sk.pairs_from(f"{sk.DATA}/test")
gtr = sk.gt_masks(train); gte = sk.gt_masks(test)
n = len(train)


def miou(P, G):
    return float(np.mean([sk.iou_from_pred(P[i], G[i]) for i in range(len(G))]))


# --- meta-training features: fold-averaged inner-CV prediction on each outer fold ---
# Resumable: each completed outer fold's contribution is checkpointed to disk, so
# an admin cancellation (SIGTERM) only loses the in-progress fold, not the batch.
CKDIR = f"outputs/nested_stack_{K_out}x{K_in}/_ckpt"
os.makedirs(CKDIR, exist_ok=True)
metaX = np.zeros((n, SZ, SZ, na), np.float32)
outer = sk.fold_val_sets(n, K_out, SEED)
t0 = time.time()
for fo in range(K_out):
    ck = f"{CKDIR}/outer{fo}.npy"
    oval_idx = outer[fo]
    if os.path.exists(ck):
        metaX[oval_idx] = np.load(ck)
        print(f"[nested] outer {fo+1}/{K_out} RESUMED from checkpoint", flush=True)
        continue
    oset = set(oval_idx.tolist())
    otr = [i for i in range(n) if i not in oset]            # outer-train indices
    oval_pairs = [train[i] for i in oval_idx]
    inner = sk.fold_val_sets(len(otr), K_in, SEED + 100 + fo)   # positions into otr
    block = np.zeros((len(oval_idx), SZ, SZ, na), np.float32)
    for ai, (a, e, at) in enumerate(BASE):
        acc = np.zeros((len(oval_idx), SZ, SZ), np.float32)
        for fi in range(K_in):
            iset = set(inner[fi].tolist())
            itr_pairs = [train[otr[j]] for j in range(len(otr)) if j not in iset]
            ival_pairs = [train[otr[j]] for j in inner[fi]]      # inner val -> early stop
            model, _ = sk.train_one(itr_pairs, ival_pairs, a, e, at, 0,
                                    sk.fold_seed(SEED, ai, fo * K_in + fi))
            acc += sk.predict_probs(model, oval_pairs)
            del model
        block[:, :, :, ai] = acc / K_in
    metaX[oval_idx] = block
    np.save(ck, block)
    print(f"[nested] outer {fo+1}/{K_out} done + checkpointed ({(time.time()-t0)/60:.0f} min)", flush=True)

# --- calibrate per arch + fit logistic-regression meta on the fold-averaged features ---
temps = []
for ai in range(na):
    T = sk.fit_temperature(metaX[:, :, :, ai], gtr)
    metaX[:, :, :, ai] = sk.calibrate(metaX[:, :, :, ai], T); temps.append(T)
from sklearn.linear_model import LogisticRegression
X = metaX.reshape(-1, na); Y = gtr.reshape(-1)
s = np.random.RandomState(0).choice(len(Y), min(2_000_000, len(Y)), replace=False)
clf = LogisticRegression(max_iter=500).fit(X[s], Y[s])
w, b = clf.coef_.ravel(), float(clf.intercept_[0])

# --- final test prediction: reuse the 5-fold-on-all-data fold-averaged probs, calibrated ---
te = np.zeros((len(test), SZ, SZ, na), np.float32)
for ai, (a, e, at) in enumerate(BASE):
    d = lambda f: f"outputs/stack_real/{a}_{e}{('_'+at) if at else ''}_fold{f}"
    acc = np.mean([np.load(d(f) + "/test_probs.npy") for f in range(5)], 0)
    te[:, :, :, ai] = sk.calibrate(acc, temps[ai])
stk = 1 / (1 + np.exp(-((te * w).sum(-1) + b)))

singles = {BASE[a][0]: miou(te[:, :, :, a], gte) for a in range(na)}
res = {"nested_kout": K_out, "nested_kin": K_in,
       "singles": singles, "best_single": max(singles.values()),
       "mean_ensemble": miou(te.mean(-1), gte), "stacked": miou(stk, gte),
       "weights": [round(float(x), 3) for x in w], "temps": [round(float(t), 2) for t in temps]}
OUTDIR = f"outputs/nested_stack_{K_out}x{K_in}"
os.makedirs(OUTDIR, exist_ok=True)
json.dump(res, open(f"{OUTDIR}/result.json", "w"), indent=2)
print(f"[nested] wrote {OUTDIR}/result.json", flush=True)
print("\n=== NESTED STACKING ===")
print(f"  best single  {res['best_single']:.4f}")
print(f"  mean ens     {res['mean_ensemble']:.4f}")
print(f"  STACKED      {res['stacked']:.4f}   (target: beat best single)")
