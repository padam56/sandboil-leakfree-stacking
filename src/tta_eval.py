"""Test-time augmentation (TTA) on the champion. Re-infers the EXISTING 5 fold
checkpoints (no retraining) under the 8-element D4 dihedral group (rotations +
flip), inverts each view, averages the probabilities across the 8 views and the
5 folds, and reports test IoU vs the no-TTA fold-averaged baseline (~0.6535).
Pure inference. Usage: python scripts/tta_eval.py
"""
import numpy as np, torch, importlib.util as u
from PIL import Image
spec = u.spec_from_file_location("sk", "scripts/stack_kfold.py")
sk = u.module_from_spec(spec); spec.loader.exec_module(sk)
from train_segmenter import build_model, transforms, DEV
SZ = sk.SZ
a, e, at = sk.BASE[0]                                    # champion = Updated SandBoilNet
ckpt = lambda f: f"outputs/stack_real/{a}_{e}_{at}_fold{f}/best.pth"

test = sk.pairs_from(f"{sk.DATA}/test"); gte = sk.gt_masks(test)
tf = transforms(False)


def d4_forward(model, x):
    """Mean of sigmoid outputs over the 8 D4 views, each inverted back to canonical orientation."""
    acc = torch.zeros(x.shape[-2:], device=x.device)
    for flip in (False, True):
        xb = torch.flip(x, dims=(-1,)) if flip else x
        for k in range(4):
            o = torch.sigmoid(model(torch.rot90(xb, k, dims=(-2, -1))))[0, 0]
            o = torch.rot90(o, -k, dims=(-2, -1))         # undo rotation
            if flip:
                o = torch.flip(o, dims=(-1,))             # undo flip
            acc += o
    return (acc / 8.0).cpu().numpy().astype(np.float32)


@torch.no_grad()
def infer(model, tta):
    out = np.zeros((len(test), SZ, SZ), np.float32)
    for i, p in enumerate(test):
        img = np.array(Image.open(p[0]).convert("RGB"))
        x = tf(image=img, mask=np.zeros(img.shape[:2], np.float32))["image"].unsqueeze(0).to(DEV)
        out[i] = d4_forward(model, x) if tta else torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return out


def miou(P):
    return float(np.mean([sk.iou_from_pred(P[i], gte[i]) for i in range(len(gte))]))


plain = np.zeros((len(test), SZ, SZ), np.float32)
tta = np.zeros((len(test), SZ, SZ), np.float32)
for f in range(5):
    m = build_model(a, e, at).to(DEV)
    m.load_state_dict(torch.load(ckpt(f), map_location=DEV)); m.eval()
    plain += infer(m, False); tta += infer(m, True)
    print(f"[tta] fold {f} done", flush=True)
    del m
    torch.cuda.empty_cache()
plain /= 5; tta /= 5

base = miou(plain); tta_iou = miou(tta)
print("\n=== CHAMPION TTA (D4, fold-averaged) ===")
print(f"  no-TTA  test IoU  {base:.4f}   (sanity ~0.6535)")
print(f"  D4-TTA  test IoU  {tta_iou:.4f}")
print(f"  delta             {tta_iou - base:+.4f}")
import json, os
os.makedirs("outputs/tta", exist_ok=True)
json.dump({"no_tta": base, "d4_tta": tta_iou, "delta": tta_iou - base},
          open("outputs/tta/champion_tta.json", "w"), indent=2)
