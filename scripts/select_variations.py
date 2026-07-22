#!/usr/bin/env python3
"""
Automated quality + diversity selector for synthetic augmentation variations.

Replaces tedious manual curation in the web UI. Given one or more pools of
generated (image, mask) candidates, it:

  1. QUALITY GATE   -- CLIP cosine of each image to the real reference centroid;
                       drop anything below the admissibility floor (off-distribution
                       / low quality). Same calibration as the per-bucket filter.
  2. DIVERSITY PICK -- greedy farthest-point sampling (k-center) in CLIP feature
                       space over the quality-passing pool, so the kept subset is
                       maximally spread out (broad coverage, no near-duplicates).
                       Optional per-source quota so every real source is represented.
  3. Writes the selected (image, mask) pairs + a manifest with scores, and reports
     the within-set diversity (mean pairwise CLIP distance) before vs after.

The point: a segmenter trained on a diverse, de-duplicated, on-distribution subset
generalises better (higher IoU) than one trained on redundant or off-distribution
variations -- and the selection is automatic.
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

REPO = Path(__file__).resolve().parents[1]
REF_DIR = REPO / "data/best_sandboils/images"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def feat(o):
    if torch.is_tensor(o): return o
    if getattr(o, "image_embeds", None) is not None: return o.image_embeds
    return o.pooler_output


def clip_embed(paths, model, proc, cache=None):
    if cache and Path(cache).exists():
        d = np.load(cache, allow_pickle=True).item()
        if all(p in d for p in paths):
            return np.stack([d[p] for p in paths])
    out, store = [], {}
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i+32]]
            e = F.normalize(feat(model.get_image_features(
                **proc(images=ims, return_tensors="pt").to(DEV))), dim=-1).cpu().numpy()
            out.append(e)
            for p, v in zip(paths[i:i+32], e): store[p] = v
    emb = np.concatenate(out)
    if cache:
        np.save(cache, store)
    return emb


def resolve_mask(ip, mask_hint):
    """mask_hint is either a filename suffix ('_predicted_mask.png') applied in the
    same dir, or a sibling-dir name ('masks') holding the same filename."""
    if mask_hint.endswith(".png") and ("_" in mask_hint and "/" not in mask_hint):
        mp = ip[:-4] + mask_hint                       # same-dir suffix (V4)
    else:
        p = Path(ip)
        mp = str(p.parent.parent / mask_hint / p.name)  # sibling dir (MaskCN: images->masks)
    return mp if os.path.exists(mp) else None


def collect_pool(spec):
    """spec = 'label:dir:img_glob:mask_hint'. Returns list of dicts."""
    label, d, img_glob, mask_hint = spec.split(":")
    items = []
    for ip in sorted(glob.glob(os.path.join(d, img_glob), recursive=True)):
        if any(s in ip for s in ("_mask", "_predicted_mask", "_corrected_mask", "_softmask", "_prob")):
            continue
        src = Path(ip).parent.name if Path(ip).parent.name.startswith("img_") else Path(ip).stem.split("_")[0]
        items.append({"label": label, "image": ip,
                      "mask": resolve_mask(ip, mask_hint), "source": src})
    return items


def farthest_point_select(emb, k, seed_idx=0):
    """Greedy k-center: pick k indices maximizing min-distance spread."""
    n = len(emb)
    if k >= n:
        return list(range(n))
    chosen = [seed_idx]
    # cosine distance = 1 - sim (emb already L2-normalised)
    d = 1.0 - emb @ emb[seed_idx]
    for _ in range(k - 1):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, 1.0 - emb @ emb[nxt])
    return chosen


def mean_pairwise_dist(emb, cap=400):
    if len(emb) > cap:
        emb = emb[np.random.RandomState(0).choice(len(emb), cap, replace=False)]
    sims = emb @ emb.T
    iu = np.triu_indices(len(emb), 1)
    return float((1.0 - sims[iu]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True,
                    help="each: label:dir:img_glob:mask_suffix")
    ap.add_argument("--keep", type=int, default=500, help="total images to keep (when --quotas unset)")
    ap.add_argument("--quotas", default="", help="per-preset quotas 'V4:375,MaskCN:75' (FPS within each)")
    ap.add_argument("--per-source-cap", type=int, default=3,
                    help="max kept per real source (0 = no cap)")
    ap.add_argument("--floor", type=float, default=0.0,
                    help="CLIP admissibility floor; 0 = auto from reference leave-one-out")
    ap.add_argument("--require-mask", action="store_true",
                    help="drop candidates without a mask (needed for segmentation)")
    ap.add_argument("--out", default=str(REPO / "data/augmented_selected"))
    args = ap.parse_args()

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval().to(DEV)
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # ---- reference centroid + auto floor (leave-one-out on the real reference) ----
    ref_paths = sorted(glob.glob(str(REF_DIR / "*.jpg")))
    ref_emb = clip_embed(ref_paths, model, proc)
    centroid = ref_emb.mean(0); centroid /= np.linalg.norm(centroid)
    if args.floor <= 0:
        loo = []
        for i in range(len(ref_emb)):
            c = np.delete(ref_emb, i, 0).mean(0); c /= np.linalg.norm(c)
            loo.append(float(ref_emb[i] @ c))
        loo = np.array(loo)
        med = np.median(loo); mad = np.median(np.abs(loo - med))
        floor = med - 2.5 * mad
    else:
        floor = args.floor
    print(f"[select] reference floor = {floor:.3f}  (N_ref={len(ref_paths)})", flush=True)

    # ---- gather candidates ----
    cand = []
    for spec in args.pools:
        c = collect_pool(spec)
        cand += c
        print(f"[select] pool '{spec.split(':')[0]}': {len(c)} candidates "
              f"({sum(1 for x in c if x['mask'])} with mask)", flush=True)
    if args.require_mask:
        cand = [c for c in cand if c["mask"]]
    if not cand:
        raise SystemExit("no candidates")

    emb = clip_embed([c["image"] for c in cand], model, proc)
    score = emb @ centroid
    for c, s in zip(cand, score):
        c["clip_score"] = float(s)

    # ---- quality gate ----
    keep_mask = score >= floor
    passed = [c for c, k in zip(cand, keep_mask) if k]
    passed_emb = emb[keep_mask]
    print(f"[select] quality gate: {len(passed)}/{len(cand)} pass floor "
          f"({100*len(passed)/len(cand):.1f}%)", flush=True)

    # ---- per-source cap (keep the highest-quality ones per source first) ----
    if args.per_source_cap > 0:
        bysrc = {}
        order = np.argsort(-passed_emb @ centroid)   # quality-desc
        sel_idx = []
        for i in order:
            s = passed[i]["source"]
            if bysrc.get(s, 0) < args.per_source_cap:
                bysrc[s] = bysrc.get(s, 0) + 1
                sel_idx.append(i)
        passed = [passed[i] for i in sel_idx]
        passed_emb = passed_emb[sel_idx]
        print(f"[select] per-source cap {args.per_source_cap}: {len(passed)} remain "
              f"across {len(bysrc)} sources", flush=True)

    # ---- diversity pick (farthest-point), optionally per-preset quota ----
    div_before = mean_pairwise_dist(passed_emb)
    quotas = {}
    if args.quotas:
        for kv in args.quotas.split(","):
            lab, n = kv.split(":"); quotas[lab] = int(n)

    if quotas:
        chosen, chosen_idx = [], []
        for lab, q in quotas.items():
            sub = [i for i, c in enumerate(passed) if c["label"] == lab]
            if not sub:
                print(f"[select] WARNING quota '{lab}': 0 candidates", flush=True); continue
            sub_emb = passed_emb[sub]
            seed = int(np.argmax(sub_emb @ centroid))
            local = farthest_point_select(sub_emb, min(q, len(sub)), seed_idx=seed)
            for li in local:
                chosen.append(passed[sub[li]]); chosen_idx.append(sub[li])
            print(f"[select] quota '{lab}': kept {min(q,len(sub))}/{len(sub)} (FPS)", flush=True)
        chosen_emb = passed_emb[chosen_idx]
    else:
        k = min(args.keep, len(passed))
        seed = int(np.argmax(passed_emb @ centroid))     # start from highest quality
        pick = farthest_point_select(passed_emb, k, seed_idx=seed)
        chosen = [passed[i] for i in pick]
        chosen_emb = passed_emb[pick]
    div_after = mean_pairwise_dist(chosen_emb)
    print(f"[select] diversity pick: kept {len(chosen)}; mean pairwise CLIP distance "
          f"{div_before:.3f} (pool) -> {div_after:.3f} (selected)", flush=True)

    # ---- write out (clear stale contents first so reruns don't accumulate) ----
    import shutil
    out = Path(args.out)
    for sub in ("images", "masks"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
        (out / sub).mkdir(parents=True, exist_ok=True)
    man = []
    by_label = {}
    for j, c in enumerate(chosen):
        sid = f"{c['label']}_{c['source']}_{j:04d}"
        ip = out / "images" / f"{sid}.png"
        shutil.copy(c["image"], ip)
        mrel = None
        if c["mask"]:
            mp = out / "masks" / f"{sid}.png"; shutil.copy(c["mask"], mp); mrel = f"masks/{sid}.png"
        by_label[c["label"]] = by_label.get(c["label"], 0) + 1
        man.append({"id": sid, "image": f"images/{sid}.png", "mask": mrel,
                    "source": c["source"], "preset": c["label"],
                    "clip_score": round(c["clip_score"], 4)})
    (out / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in man))
    summary = {"n_selected": len(chosen), "floor": round(float(floor), 4),
               "diversity_pool": round(div_before, 4), "diversity_selected": round(div_after, 4),
               "by_preset": by_label, "with_mask": sum(1 for m in man if m["mask"])}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n[select] SUMMARY"); print(json.dumps(summary, indent=2))
    print(f"[select] wrote -> {out}")


if __name__ == "__main__":
    main()
