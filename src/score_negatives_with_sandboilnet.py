#!/usr/bin/env python3
"""Run the baseline SandBoilNet over a directory of synthetic negative
images and write a confusion-score sidecar per image.

For each <name>.png writes <name>_confusion.json:
  {
    "score":    0.0-1.0   (fraction of pixels the model labels positive)
    "max_prob": 0.0-1.0   (peak per-pixel sandboil probability)
    "threshold": 0.5      (binarisation threshold)
  }

A high score means the baseline model is fooled by this synthetic
negative, i.e. it is a gold-tier hard-negative worth prioritising in
the segmentation network's negative-phase training step.

The pipeline reuses the same TF + SandBoilNet HDF5 weights as the
sandboil mask predictor (predict_sandboil_masks.py).
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU; don't fight diffusion

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = BASE / "external" / "levee-detection-app" / "sandboil_best_model.h5"
MODEL_PATH = Path(os.environ.get("SANDBOIL_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
THRESH = 0.5


def main():
    if len(sys.argv) < 2:
        print("usage: score_negatives_with_sandboilnet.py <batch_dir> [<batch_dir> ...]",
              file=sys.stderr)
        sys.exit(2)
    targets = [Path(p).resolve() for p in sys.argv[1:]]
    images: list[Path] = []
    for d in targets:
        if not d.exists():
            print(f"  skip missing dir: {d}")
            continue
        # follow symlinks; manifest entries point to the real generated file
        for p in sorted(d.rglob("*.png")):
            n = p.name
            if (n.startswith("_") or
                "mask" in n.lower() or
                p.stem.endswith("_hd1024") or
                p.stem.endswith("_confusion")):
                continue
            # Skip only when BOTH sidecars already exist: confusion JSON
            # plus the visual predicted-mask PNG. Older scoring passes
            # wrote only the JSON; rescanning those adds the mask.
            # Use p.stem (not resolved.stem) so the check matches the
            # write location below; otherwise symlinks cause rescoring.
            conf = p.with_name(p.stem + "_confusion.json")
            mask = p.with_name(p.stem + "_predicted_mask.png")
            if conf.exists() and mask.exists():
                continue
            images.append(p)
    if not images:
        print("nothing to score (every image already has a confusion sidecar)")
        return 0

    print(f"loading model: {MODEL_PATH}")
    BACKEND_DIR = MODEL_PATH.parent / "backend"
    sys.path.insert(0, str(BACKEND_DIR))
    from app.compat import CUSTOM_OBJECTS
    import tensorflow as tf
    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False,
                                          custom_objects=CUSTOM_OBJECTS)
    ih, iw = model.input_shape[1], model.input_shape[2]
    print(f"model input: {ih}x{iw}")
    print(f"scoring {len(images)} negative images ...")

    for idx, p in enumerate(images, 1):
        try:
            orig = Image.open(p).convert("RGB")
            orig_size = orig.size  # (W, H)
            im = orig.resize((iw, ih), Image.LANCZOS)
        except Exception as e:
            print(f"  [{idx}/{len(images)}] SKIP {p.name}: {e}")
            continue
        arr = np.asarray(im, dtype=np.float32) / 255.0
        prob = model.predict(arr[None, ...], verbose=0)[0]
        if prob.ndim == 3 and prob.shape[-1] == 1:
            prob = prob[..., 0]
        binmask = (prob >= THRESH).astype(np.uint8) * 255
        score = float((binmask > 0).mean())  # fraction of pixels flagged
        max_prob = float(prob.max())

        # Confusion-score JSON (numerical summary)
        conf_sidecar = p.with_name(p.stem + "_confusion.json")
        conf_sidecar.write_text(json.dumps({
            "score": round(score, 4),
            "max_prob": round(max_prob, 4),
            "threshold": THRESH,
        }, indent=2))

        # Visual mask sidecar: where the model thinks the sandboil is.
        # Saved at the image's native resolution so the gallery overlay
        # composites cleanly. Nearest-neighbour upsampling keeps the
        # binary boundary crisp.
        mask_img = Image.fromarray(binmask, mode="L").resize(orig_size, Image.NEAREST)
        mask_sidecar = p.with_name(p.stem + "_predicted_mask.png")
        mask_img.save(mask_sidecar, "PNG", optimize=True)

        flag = "★" if score > 0.05 else " "  # gold-tier confuser
        print(f"  [{idx}/{len(images)}] {flag} {p.name}  score={score:.3f}  max_p={max_prob:.3f}")

    print(f"done. wrote {len(images)} confusion sidecars + masks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
