"""Is the 0.654 IoU ceiling the MODEL or the LABELS?

Sand-boil GT masks are hand-drawn convex-hull blobs with fuzzy rims. This runs
the champion on the 51 test images and recomputes IoU while ignoring a t-pixel
band around each GT boundary (a standard boundary-tolerant / trimap eval). If IoU
climbs toward 0.70 as we forgive a 1-3 px rim, the ceiling is LABEL fuzz, not the
model -- an honest path to a higher number (refine eval labels), not a hack.
Also reports a bootstrap 95% CI so we know what is signal vs the 51-image noise.

CPU-only; no GPU needed. Usage: python src/boundary_iou_diag.py
"""
import os, sys
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_segmenter as T

CKPT = "/home/pthapa/Dreambooth/outputs/seg/Unet_tu-convnext_small_scse_s42/best.pth"
DEV = "cpu"
SZ = T.SZ

model = T.build_model("Unet", "tu-convnext_small", "scse", pretrained=False, in_channels=3)
model.load_state_dict(torch.load(CKPT, map_location="cpu"))
model.eval().to(DEV)
tf = T.transforms(False)
pairs = T.pairs_from(f"{T.DATA}/test")
print(f"[diag] champion on {len(pairs)} test images (CPU)...", flush=True)


def predict(ip):
    img = np.array(Image.open(ip).convert("RGB"))
    x = tf(image=img, mask=np.zeros(img.shape[:2], np.float32))["image"].unsqueeze(0).to(DEV)
    with torch.no_grad():
        return torch.sigmoid(model(x))[0, 0].cpu().numpy() > 0.5


def load_gt(mp):
    return np.array(Image.open(mp).convert("L").resize((SZ, SZ), Image.NEAREST)) > 127


def boundary_band(gt, t):
    if t <= 0:
        return np.zeros_like(gt, bool)
    k = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
    d = cv2.dilate(gt.astype(np.uint8), k)
    e = cv2.erode(gt.astype(np.uint8), k)
    return (d > 0) & (e == 0)


preds, gts = [], []
for i, (ip, mp) in enumerate(pairs):
    preds.append(predict(ip)); gts.append(load_gt(mp))
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(pairs)}", flush=True)


def stats(p, g, t):
    v = ~boundary_band(g, t)
    pv, gv = p & v, g & v
    return int(np.sum(pv & gv)), int(np.sum(pv & ~gv)), int(np.sum(~pv & gv))


print("\n=== boundary-tolerant IoU (forgive a t-px band around the GT rim) ===")
per_t = {}
for t in [0, 1, 2, 3, 5]:
    s = [stats(p, g, t) for p, g in zip(preds, gts)]
    TP = sum(x[0] for x in s); FP = sum(x[1] for x in s); FN = sum(x[2] for x in s)
    micro = TP / (TP + FP + FN + 1e-9)
    pim = np.mean([(x[0] / (x[0] + x[1] + x[2] + 1e-9)) for x in s])
    per_t[t] = (micro, pim, s)
    print(f"  t={t}px  micro_IoU={micro:.4f}   per-image_mean_IoU={pim:.4f}")

# bootstrap 95% CI on micro IoU at t=0 (resample images)
s0 = per_t[0][2]; n = len(s0); rng = np.random.RandomState(0)
boots = []
for _ in range(5000):
    idx = rng.randint(0, n, n)
    TP = sum(s0[i][0] for i in idx); FP = sum(s0[i][1] for i in idx); FN = sum(s0[i][2] for i in idx)
    boots.append(TP / (TP + FP + FN + 1e-9))
boots = np.array(boots)
print(f"\nmicro IoU @t=0 = {per_t[0][0]:.4f}   bootstrap 95% CI [{np.percentile(boots,2.5):.4f}, {np.percentile(boots,97.5):.4f}]")
print(f"gain from forgiving a 2px rim: +{per_t[2][0]-per_t[0][0]:.4f} IoU")
print("[diag] interpretation: if t=2px IoU >= ~0.70, the ceiling is label-rim fuzz, not the model.")
