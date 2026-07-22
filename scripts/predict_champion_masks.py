#!/usr/bin/env python3
"""Predict sand-boil masks with the CHAMPION segmenter (Unet/tu-convnext_small
/scSE, ~0.66 test IoU) instead of the old Keras SandBoilNet baseline (0.558).

The Convex-Hull-Annotator (CHA) machinery is UNCHANGED; we just feed it the
champion's sigmoid probability map instead of the old model's. Drop-in
replacement for predict_sandboil_masks.py: writes <name>_predicted_mask.png.

Runs in dl_venv (PyTorch), CPU or GPU. Importable:
    from predict_champion_masks import load_champion, load_cha, predict_mask
"""
from __future__ import annotations
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from train_segmenter import build_model, SZ, MEAN, STD  # exact training config

# Best champion seed (test IoU 0.6589). Override with CHAMPION_CKPT.
DEFAULT_CKPT = Path(os.environ.get(
    "CHAMPION_CKPT",
    str(REPO / "outputs/seg/Unet_tu-convnext_small_scse_s2/best.pth")))
CHA_DIR = REPO / "external/Convex_Hull_Annotator"
# Convex-hull domain spec. Defaults to sandboil; the server overrides this to
# sinkhole.json (via the CHA_SPEC env var) when running the sinkhole champion,
# so sinkhole masks get collapse-geometry rules instead of sandboil ones.
CHA_SPEC = Path(os.environ.get("CHA_SPEC", str(CHA_DIR / "domain_specs/sandboil.json")))

_TF = A.Compose([A.Resize(SZ, SZ), A.Normalize(mean=MEAN, std=STD), ToTensorV2()],
                is_check_shapes=False)


def load_champion(ckpt: Path = DEFAULT_CKPT, device: str | None = None):
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("Unet", "tu-convnext_small", "scse", pretrained=False).to(dev)
    model.load_state_dict(torch.load(str(ckpt), map_location=dev))
    model.eval()
    model._dev = dev
    print(f"champion loaded: {ckpt} on {dev}")
    return model


def load_cha():
    """The SAME convex-hull post-processor; only its input prob-map changes."""
    if (CHA_DIR / "convex_hull.py").exists():
        sys.path.insert(0, str(CHA_DIR))
        from convex_hull import CHA  # type: ignore
        return CHA.from_spec(str(CHA_SPEC)) if CHA_SPEC.exists() else CHA()
    return None


@torch.no_grad()
def champion_prob_map(model, img: Image.Image) -> np.ndarray:
    """Champion sigmoid probability map at SZxSZ, float in [0,1]."""
    x = _TF(image=np.asarray(img.convert("RGB")))["image"].unsqueeze(0).to(model._dev)
    return torch.sigmoid(model(x))[0, 0].float().cpu().numpy()


def predict_mask(model, cha, img: Image.Image, out_size: int | None = None,
                 use_cha: bool = True) -> np.ndarray:
    """Champion prob-map -> (optional CHA cleanup) -> bool mask at out_size."""
    prob = champion_prob_map(model, img)                 # SZxSZ float
    if use_cha and cha is not None:
        raster = cha(prob).raster_mask                   # CHA on the champion prob-map
        out = np.asarray(raster) > 127
    else:
        out = prob > 0.5
    sz = out_size or img.size[1]
    if out.shape != (sz, sz):
        out = np.asarray(Image.fromarray((out * 255).astype(np.uint8))
                         .resize((sz, sz), Image.NEAREST)) > 127
    return out


def _predict_one(model, cha, p: str, use_cha: bool, suffix: str) -> None:
    """Write <stem><suffix>.png (binary mask) + <stem>_predicted_prob.png (soft
    prob map), matching predict_sandboil_masks.py's sidecar contract."""
    img = Image.open(p).convert("RGB")
    W, H = img.size
    prob = champion_prob_map(model, img)                       # SZxSZ float
    m = predict_mask(model, cha, img, out_size=H, use_cha=use_cha)
    base = os.path.splitext(p)[0]
    Image.fromarray((m.astype(np.uint8) * 255)).save(base + suffix + ".png")
    prob_img = Image.fromarray((prob * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    prob_img.save(base + "_predicted_prob.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", help="dirs of PNGs to predict masks for")
    ap.add_argument("--single", help="predict a single image file")
    ap.add_argument("--files", nargs="*", default=None,
                    help="explicit list of image files to predict (one model load); "
                         "used by the studio for per-image / per-page Compute Masks")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--no-cha", action="store_true", help="raw sigmoid>0.5, skip convex-hull cleanup")
    ap.add_argument("--suffix", default="_predicted_mask")
    ap.add_argument("--force", action="store_true", help="re-predict even if a mask sidecar exists")
    args = ap.parse_args()

    model = load_champion(Path(args.ckpt))
    cha = None if args.no_cha else load_cha()

    if args.single:
        _predict_one(model, cha, args.single, not args.no_cha, args.suffix)
        print(f"done (single): {args.single}")
        return

    # Explicit file list (per-image / per-page from the studio). Any format
    # (jpg/png); one model load handles all. Mirrors the dir-walk logging so
    # the server's status poller (predicting N / [i/N] / done. wrote) works.
    if args.files is not None:
        files = [f for f in args.files if os.path.isfile(f)]
        if not args.force:
            files = [f for f in files
                     if not os.path.exists(os.path.splitext(f)[0] + args.suffix + ".png")]
        print(f"predicting {len(files)} images")
        if not files:
            print("nothing to predict"); return
        for i, p in enumerate(files):
            _predict_one(model, cha, p, not args.no_cha, args.suffix)
            print(f"  [{i + 1}/{len(files)}]")
        print(f"done. wrote {len(files)}")
        return

    pngs = []
    for d in args.dirs:
        pngs += [p for p in glob.glob(os.path.join(d, "**", "*.png"), recursive=True)
                 if args.suffix not in p and "_predicted_prob" not in p
                 and "_mask" not in os.path.basename(p)]
    if not args.force:                                    # skip already-predicted
        pngs = [p for p in pngs if not os.path.exists(os.path.splitext(p)[0] + args.suffix + ".png")]
    print(f"predicting {len(pngs)} images")
    for i, p in enumerate(pngs):
        _predict_one(model, cha, p, not args.no_cha, args.suffix)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(pngs)}")
    print("done")


if __name__ == "__main__":
    main()
