#!/usr/bin/env python3
"""
Zero-shot SAM / SAM2 baseline on the 51 held-out real test images.

Motivation (audit finding): SAM sits inside this paper's own dataset-curation
pipeline (images kept when manual annotation agrees with an initial SAM mask),
yet SAM is never reported as a segmentation baseline. This closes that gap under
three prompting regimes, all evaluated with the paper's per-image-mean IoU:

  * automatic  : SAM automatic mask generation; each predicted mask matched to
                 the ground truth by best IoU, then unioned over kept masks
                 (a generous "did SAM find the boil at all" upper-ish read).
  * oracle_pt  : one positive point prompt at the GT centroid (per instance).
  * oracle_box : the GT bounding box as a box prompt (per instance).

Oracle regimes use the GT to place prompts, so they are optimistic upper bounds
on prompted SAM, not a fair automatic pipeline; reported honestly as such.

Weights are read from HF_HOME (pre-downloaded on the login node). Model id via
--model (default facebook/sam2.1-hiera-large). Run on a GPU node.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image

DATA = os.environ.get("SEG_DATA", "/home/pthapa/scratch/data204")
SZ = 512


def pairs(split):
    o = []
    for ip in sorted(glob.glob(f"{DATA}/{split}/images/*")):
        s = os.path.splitext(os.path.basename(ip))[0]
        mp = f"{DATA}/{split}/masks/{s}.png"
        if os.path.exists(mp):
            o.append((ip, mp))
    return o


def gt_at(mp):
    return (np.array(Image.open(mp).convert("L").resize((SZ, SZ), Image.NEAREST)) > 127).astype(np.uint8)


def iou(a, b):
    a = a.astype(bool); b = b.astype(bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else (1.0 if not b.any() else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/sam2.1-hiera-large")
    ap.add_argument("--out", default="/home/pthapa/Dreambooth/outputs/sam_zeroshot.json")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    test = pairs("test")
    from scipy import ndimage

    is_sam2 = "sam2" in args.model.lower()
    if is_sam2:
        from transformers import Sam2Model, Sam2Processor
        model = Sam2Model.from_pretrained(args.model).to(dev).eval()
        proc = Sam2Processor.from_pretrained(args.model)
    else:
        from transformers import SamModel, SamProcessor
        model = SamModel.from_pretrained(args.model).to(dev).eval()
        proc = SamProcessor.from_pretrained(args.model)

    def auto_masks(pil):
        """Grid-of-points automatic proxy (no AMG dependency): prompt a coarse
        point grid, union the masks whose predicted-IoU score clears a floor.
        No ground truth is used, so this is a fair automatic segmentation."""
        W, H = pil.size
        gx = np.linspace(W * 0.1, W * 0.9, 8)
        gy = np.linspace(H * 0.1, H * 0.9, 8)
        pts = [[[float(x), float(y)]] for y in gy for x in gx]
        masks = []
        try:
            for i in range(0, len(pts), 16):
                batch = pts[i:i + 16]
                inp = proc(pil, input_points=[batch], return_tensors="pt").to(dev)
                with torch.no_grad():
                    o = model(**inp)
                m = proc.post_process_masks(o.pred_masks.cpu(),
                                            inp["original_sizes"].cpu())[0]  # (Nobj,3,H,W)
                sc = o.iou_scores.cpu().numpy()[0]                            # (Nobj,3)
                for j in range(m.shape[0]):
                    k = int(sc[j].argmax())
                    if sc[j, k] > 0.7:
                        seg = m[j, k].numpy().astype(np.uint8)
                        if 0 < seg.sum() < 0.5 * H * W:   # drop whole-image masks
                            masks.append(seg)
        except Exception as e:
            print("  auto failed:", e, flush=True)
        return masks

    def prompt_mask(pil, points=None, boxes=None):
        inp = proc(pil, input_points=points, input_boxes=boxes, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model(**inp)
        m = proc.post_process_masks(o.pred_masks.cpu(),
                                    inp["original_sizes"].cpu())[0][0]  # (3,H,W), first object
        scores = o.iou_scores.cpu().numpy()[0, 0]                        # (3,)
        best = m[int(scores.argmax())].numpy().astype(np.uint8)
        return best

    res = {"model": args.model, "auto": [], "oracle_pt": [], "oracle_box": []}
    for k, (ip, mp) in enumerate(test):
        pil = Image.open(ip).convert("RGB")
        W0, H0 = pil.size
        g = gt_at(mp)

        masks = auto_masks(pil)
        if masks:
            best_union = np.zeros((SZ, SZ), np.uint8)
            for m in masks:
                mr = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((SZ, SZ), Image.NEAREST)) > 127
                if iou(mr, g) > 0.1:
                    best_union |= mr
            res["auto"].append(iou(best_union, g))
        else:
            res["auto"].append(0.0)

        gfull = np.array(Image.open(mp).convert("L")) > 127
        lab, n = ndimage.label(gfull)
        if n == 0:
            res["oracle_pt"].append(1.0 if not g.any() else 0.0)
            res["oracle_box"].append(1.0 if not g.any() else 0.0)
            continue
        pt_union = np.zeros((SZ, SZ), np.uint8)
        box_union = np.zeros((SZ, SZ), np.uint8)
        for c in range(1, n + 1):
            ys, xs = np.where(lab == c)
            if len(ys) < 50:
                continue
            cy, cx = int(ys.mean()), int(xs.mean())
            try:  # input_points: 4 levels [image][object][point][coord]
                pm = prompt_mask(pil, points=[[[[float(cx), float(cy)]]]])
                pmr = np.array(Image.fromarray(pm * 255).resize((SZ, SZ), Image.NEAREST)) > 127
                pt_union |= pmr
            except Exception as e:
                print("  pt failed", e, flush=True)
            try:  # input_boxes: 3 levels [image][box][coord], python floats
                bm = prompt_mask(pil, boxes=[[[float(xs.min()), float(ys.min()),
                                               float(xs.max()), float(ys.max())]]])
                bmr = np.array(Image.fromarray(bm * 255).resize((SZ, SZ), Image.NEAREST)) > 127
                box_union |= bmr
            except Exception as e:
                print("  box failed", e, flush=True)
        res["oracle_pt"].append(iou(pt_union, g))
        res["oracle_box"].append(iou(box_union, g))
        if k % 10 == 0:
            print(f"[sam] {k+1}/{len(test)} auto={res['auto'][-1]:.3f} "
                  f"pt={res['oracle_pt'][-1]:.3f} box={res['oracle_box'][-1]:.3f}", flush=True)

    summary = {k: float(np.mean(v)) for k, v in res.items() if isinstance(v, list)}
    out = {"model": args.model, "miou": summary, "per_image": {k: res[k] for k in ["auto", "oracle_pt", "oracle_box"]}}
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"[sam] mIoU: {summary}\n[sam] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
