"""Build the results figures for the repaired, texture-diverse final ensemble.

The number-critical panels (stacking bars, CV-design ladder, meta-weights,
lever summary) are hardcoded to the values reported in the paper tables so the
figures can never drift from the text. The distributional panels (per-image IoU
violin, PR/ROC curves, calibration reliability) are reconstructed live from the
final-ensemble member predictions at the leak-free OOF-tuned operating point.

Run with SEG_DATA=/home/pthapa/scratch/data204 (dl_venv python).
"""
from __future__ import annotations
import os
# The OOF/test prediction cubes (outputs/stack_*/.../oof_*.npy) were computed on
# the canonical 204-image training split staged at scratch/data204. A bare run
# would otherwise fall back to the repo copy in data/sandboil_data, which has had
# images removed (199 now) and mis-indexes the 204-length OOF cube (IndexError),
# or -- worse, if counts happened to match -- silently reconstruct wrong numbers.
# Pin the documented split unless the caller deliberately overrides SEG_DATA.
os.environ.setdefault("SEG_DATA", "/home/pthapa/scratch/data204")
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import importlib.util as u

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).parent
spec = u.spec_from_file_location("sk", str(ROOT / "scripts/stack_kfold.py"))
sk = u.module_from_spec(spec); spec.loader.exec_module(sk)
SZ = sk.SZ

# final ensemble: champion + texture-diverse Texture-SE + three family champions
MEMBERS = [
    ("Unet", "tu-convnext_small", "scse", "stack_enhanced", "SandBoilNet"),
    ("Unet", "tu-convnext_small", "texse", "stack_enhanced", "Texture-SE"),
    ("Segformer", "mit_b2", "", "stack_enhanced", "SegFormer"),
    ("FPN", "tu-convnext_small", "", "stack_enhanced", "FPN"),
    ("UnetPlusPlus", "efficientnet-b4", "", "stack_real", "U-Net++"),
]
NAMES = [m[4] for m in MEMBERS]
test = sk.pairs_from(f"{sk.DATA}/test"); gte = (sk.gt_masks(test) > 0)
train = sk.pairs_from(f"{sk.DATA}/train"); gtr = (sk.gt_masks(train) > 0)
assert len(train) == 204 and len(test) == 51, (
    f"expected the canonical 204-train / 51-test split (SEG_DATA={sk.DATA}), got "
    f"{len(train)}/{len(test)}: the OOF prediction cubes were built on 204 train "
    "images and will mis-index against any other split")


def mdir(a, e, at, root, f):
    return f"{ROOT}/outputs/{root}/{a}_{e}{('_' + at) if at else ''}_fold{f}"


# reconstruct calibrated OOF + test cubes and the LR stack
na = len(MEMBERS)
oof = np.zeros((len(train), SZ, SZ, na), np.float32)
te = np.zeros((len(test), SZ, SZ, na), np.float32)
oof_raw = np.zeros((len(train), SZ, SZ, na), np.float32)
temps = []
for ai, (a, e, at, root, _n) in enumerate(MEMBERS):
    acc = np.zeros((len(test), SZ, SZ), np.float32)
    for f in range(5):
        d = mdir(a, e, at, root, f)
        ix = np.load(d + "/oof_idx.npy")
        op = np.load(d + "/oof_probs.npy").astype(np.float32)
        oof_raw[ix, :, :, ai] = op
        acc += np.load(d + "/test_probs.npy").astype(np.float32)
    T = sk.fit_temperature(oof_raw[:, :, :, ai], gtr.astype(np.uint8))
    oof[:, :, :, ai] = sk.calibrate(oof_raw[:, :, :, ai], T)
    te[:, :, :, ai] = sk.calibrate(acc / 5, T)
    temps.append(round(float(T), 2))
from sklearn.linear_model import LogisticRegression
X, Y = oof.reshape(-1, na), gtr.reshape(-1).astype(np.uint8)
s = np.random.RandomState(0).choice(len(Y), 2_000_000, replace=False)
clf = LogisticRegression(max_iter=500, C=1.0).fit(X[s], Y[s])
w, b = clf.coef_.ravel(), float(clf.intercept_[0])
stk = 1 / (1 + np.exp(-((te * w).sum(-1) + b)))
stk_oof = 1 / (1 + np.exp(-((oof * w).sum(-1) + b)))


def iou_img(P, G, thr):
    p = P >= thr
    return np.array([(p[i] & G[i]).sum() / max((p[i] | G[i]).sum(), 1) for i in range(len(G))])


def tune(oof_scores):
    best_t, best_v = 0.5, -1
    for t in np.arange(0.30, 0.71, 0.02):
        v = iou_img(oof_scores, gtr, t).mean()
        if v > best_v:
            best_v, best_t = v, float(t)
    return best_t


THR = tune(stk_oof)                       # leak-free OOF-tuned operating point

# ---------- 1) stacking bars (real-only, table-consistent) ----------
BEST_SINGLE, MEAN_ENS, CV_STACK = 0.648, 0.653, 0.653
fig, ax = plt.subplots(figsize=(5.0, 3.2), dpi=200)
x = np.arange(3); vals = [BEST_SINGLE, MEAN_ENS, CV_STACK]
# slate = single model, violet = ensemble/stack (matches Fig 10)
pt_cols = ["#64748b", "#6d28d9", "#6d28d9"]
ax.plot(x, vals, "-", color="#cbd5e1", lw=1.2, zorder=2)
ax.scatter(x, vals, s=70, color=pt_cols, ec="#0f172a", lw=0.8, zorder=3)
ax.axhline(BEST_SINGLE, ls="--", c="#334155", lw=1.2, zorder=1)
ax.text(2.46, BEST_SINGLE + 0.0006, "best single 0.648", fontsize=7.4, color="#334155", ha="right")
for xi, v in zip(x, vals):
    ax.text(xi, v + 0.0011, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, color="#0f172a")
ax.set_xticks(x); ax.set_xticklabels(["best single", "mean ens.", "CV-stack"], fontsize=9)
ax.set_xlim(-0.5, 2.55); ax.set_ylim(0.640, 0.658)
ax.set_ylabel("test IoU"); ax.grid(axis="y", color="#e2e8f0", lw=0.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("The final ensemble edges past the best single model", fontsize=9.7, weight="bold")
fig.tight_layout(); fig.savefig(HERE / "stacking_bars.pdf", bbox_inches="tight")
fig.savefig(HERE / "stacking_bars.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- 2) per-image IoU violin (final ensemble, tuned thr) ----------
best_a = int(np.argmax([iou_img(te[:, :, :, a], gte, THR).mean() for a in range(na)]))
data = [iou_img(te[:, :, :, best_a], gte, THR), iou_img(te.mean(-1), gte, THR), iou_img(stk, gte, THR)]
fig, ax = plt.subplots(figsize=(5.0, 3.2), dpi=200)
parts = ax.violinplot(data, showmeans=True, showextrema=True)
for pc, c in zip(parts['bodies'], ["#64748b", "#6d28d9", "#6d28d9"]):
    pc.set_facecolor(c); pc.set_alpha(0.5)
ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["best single", "mean ens.", "CV-stack"], fontsize=9)
ax.set_ylabel("per-image test IoU")
ax.set_title("Per-image IoU distribution (final ensemble)", fontsize=10, weight="bold")
fig.tight_layout(); fig.savefig(HERE / "iou_violin.pdf", bbox_inches="tight")
fig.savefig(HERE / "iou_violin.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- 3) PR + ROC (threshold-independent curves) ----------
rng = np.random.RandomState(0)
idx = rng.choice(len(test) * SZ * SZ, 600_000, replace=False)
G = gte.reshape(-1)[idx]
from sklearn.metrics import average_precision_score, roc_auc_score
def curves(P):
    # 60 thresholds keeps the PR knee smooth
    p = P.reshape(-1)[idx]; ths = np.linspace(0.01, 0.99, 60); pr, rc, tpr, fpr = [], [], [], []
    for t in ths:
        pp = p >= t; TP = (pp & G).sum(); FP = (pp & ~G).sum(); FN = (~pp & G).sum(); TN = (~pp & ~G).sum()
        tpr.append(TP / max(TP + FN, 1)); fpr.append(FP / max(FP + TN, 1))
        if TP + FP > 0:
            pr.append(TP / (TP + FP)); rc.append(TP / max(TP + FN, 1))
    return pr, rc, tpr, fpr


def scores(P):
    p = P.reshape(-1)[idx]
    return average_precision_score(G, p), roc_auc_score(G, p)
# portrait 2x1 so the figure is natively column-shaped
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, 6.1), dpi=200)
cols = plt.cm.viridis(np.linspace(0, 0.85, na))
# the members are family champions, so the curves overlap closely by design
for ai in range(na):
    pr, rc, tpr, fpr = curves(te[:, :, :, ai])
    a1.plot(rc, pr, color=cols[ai], lw=1.2, label=NAMES[ai])
    a2.plot(fpr, tpr, color=cols[ai], lw=1.2)
pr, rc, tpr, fpr = curves(stk)
a1.plot(rc, pr, "k-", lw=2, label="CV-stack"); a2.plot(fpr, tpr, "k-", lw=2)
a1.set_xlabel("recall"); a1.set_ylabel("precision")
a1.set_title("Precision-Recall", fontsize=9, weight="bold")
# one legend: both panels draw the same six models
a1.legend(fontsize=6.5, frameon=False)
# full 0-1 axes keep the chance diagonal in frame
a2.plot([0, 1], [0, 1], ":", c="#94a3b8")
a2.set_xlabel("FPR"); a2.set_ylabel("TPR")
a2.set_title("ROC", fontsize=9, weight="bold")
fig.tight_layout(); fig.savefig(HERE / "proc.pdf", bbox_inches="tight")
fig.savefig(HERE / "proc.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- 4) weights x temperature (table-consistent) ----------
WN = np.array([0.127, 0.236, 0.281, 0.297, 0.059])   # normalised |w_a|, final ensemble
TMP = np.array([0.90, 0.90, 1.50, 2.10, 1.10])
order = np.argsort(WN)
fig, ax = plt.subplots(figsize=(5.0, 3.0), dpi=200)
norm = matplotlib.colors.TwoSlopeNorm(vmin=0.6, vcenter=1.0, vmax=2.2)
cols = plt.cm.coolwarm(norm(TMP))
ax.barh(np.arange(na), WN[order], color=cols[order], ec="#334155", zorder=3)
for i, oi in enumerate(order):
    ax.text(WN[oi] + 0.006, i, f"T={TMP[oi]:.2f}", va="center", fontsize=7.6, zorder=4)
ax.set_yticks(np.arange(na)); ax.set_yticklabels([NAMES[oi] for oi in order], fontsize=8.6)
for lab, oi in zip(ax.get_yticklabels(), order):
    if NAMES[oi] in ("SandBoilNet", "Texture-SE"):
        lab.set_fontweight("bold")
ax.set_xlabel("normalised meta-weight  $|w_a|$"); ax.set_xlim(0, WN.max() * 1.3)
ax.grid(axis="x", color="#e2e8f0", lw=0.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("The stack leans on the diverse members", fontsize=9.5, weight="bold")
sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=norm); fig.colorbar(sm, ax=ax, label="$T_a$", fraction=0.04)
fig.tight_layout(); fig.savefig(HERE / "weights_temp.pdf", bbox_inches="tight")
fig.savefig(HERE / "weights_temp.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- 5) calibration reliability (before/after temp, most overconfident arch) ----------
gtrf = gtr.reshape(-1); bins = np.linspace(0, 1, 11); ctr = (bins[:-1] + bins[1:]) / 2
def reliab(P):
    p = P.reshape(-1); out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi); out.append(gtrf[m].mean() if m.sum() > 50 else np.nan)
    return out
ai_show = int(np.argmax(temps))
raw = reliab(oof_raw[:, :, :, ai_show])
cal = reliab(sk.calibrate(oof_raw[:, :, :, ai_show], temps[ai_show]))
fig, ax = plt.subplots(figsize=(4.4, 3.4), dpi=200)
ax.plot([0, 1], [0, 1], ":", c="#94a3b8", label="perfect")
ax.plot(ctr, raw, "o-", c="#b91c1c", lw=1.4, ms=4, label="before (raw)")
ax.plot(ctr, cal, "s-", c="#15803d", lw=1.4, ms=4, label="after temp.")
ax.set_xlabel("predicted probability"); ax.set_ylabel("empirical frequency")
ax.set_title(f"Calibration reliability: {NAMES[ai_show]} ($T={temps[ai_show]:.2f}$)",
             fontsize=9.5, weight="bold"); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "calibration.pdf", bbox_inches="tight")
fig.savefig(HERE / "calibration.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- 6) CV-design ladder: best-single vs stacked, per design ----------
labels = ["5-fold", "10-fold", "nested\n5$\\times$5"]
best = [0.648, 0.655, 0.641]     # best single per design
stak = [0.645, 0.652, 0.636]     # calibrated stack per design
fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=200)
xs = np.arange(len(labels))
ax.plot(xs, best, "-o", color="#64748b", ms=7, mec="#0f172a", mew=0.8, lw=1.3,
        zorder=3, label="best single")
ax.plot(xs, stak, "-o", color="#6d28d9", ms=7, mec="#0f172a", mew=0.8, lw=1.3,
        zorder=3, label="CV stack")
for x_, v in zip(xs, best):
    ax.text(x_, v + 0.0018, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, color="#334155")
for x_, v in zip(xs, stak):
    ax.text(x_, v - 0.0018, f"{v:.3f}", ha="center", va="top", fontsize=7.8, color="#6d28d9")
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_xlim(-0.45, len(labels) - 0.35); ax.set_ylim(0.628, 0.663)
ax.set_ylabel("test IoU"); ax.grid(axis="y", color="#e2e8f0", lw=0.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="lower left", ncol=2)
ax.set_title("The stack sits just below the best single at every CV design",
             fontsize=9.3, weight="bold")
fig.tight_layout(); fig.savefig(HERE / "cv_ladder.pdf", bbox_inches="tight")
fig.savefig(HERE / "cv_ladder.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- 7) lever summary (single-split 3-seed deltas vs matched control) ----------
levers = [
    ("Texture-SE attention", +0.024, "tex"),
    ("Best synthetic generator (V2)", +0.015, "pos"),
    ("Atrous-SE attention", +0.003, "pos"),
    ("TC-SE attention", -0.013, "neg"),
    ("Merged synthetic pool", -0.018, "neg"),
    ("Hard-negative mining", -0.023, "neg"),
    ("Higher resolution (1024px)", -0.041, "neg"),
]
levers.sort(key=lambda z: z[1])
names_l = [x[0] for x in levers]; dl = np.array([x[1] for x in levers])
cmap = {"tex": "#15803d", "pos": "#86efac", "neg": "#b91c1c"}
colors_l = [cmap[x[2]] for x in levers]
fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=200)
ax.barh(np.arange(len(dl)), dl, color=colors_l, ec="#334155")
ax.axvline(0, c="#334155", lw=1)
for i, v in enumerate(dl):
    ax.text(v + (0.0012 if v >= 0 else -0.0012), i, f"{v:+.3f}",
            va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
ax.set_yticks(np.arange(len(dl))); ax.set_yticklabels(names_l, fontsize=8)
ax.set_xlabel("$\\Delta$ test IoU vs matched control"); ax.set_xlim(-0.052, 0.034)
ax.set_title("Texture-SE is the reproducible single-model lever", fontsize=10, weight="bold")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#15803d", label="Texture-SE (+0.024)"),
                   Patch(color="#86efac", label="other positive"),
                   Patch(color="#b91c1c", label="negative")],
          fontsize=6.8, frameon=False, loc="upper left", borderaxespad=0.4)
fig.tight_layout(); fig.savefig(HERE / "lever_summary.pdf", bbox_inches="tight")
fig.savefig(HERE / "lever_summary.png", dpi=150, bbox_inches="tight"); plt.close(fig)

print("wrote: stacking_bars, iou_violin, proc, weights_temp, calibration, cv_ladder, lever_summary")
