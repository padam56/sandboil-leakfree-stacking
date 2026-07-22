# Leak-Free Cross-Validated Stacking for Sand-Boil Segmentation

Code accompanying:

> **Leak-Free Cross-Validated Stacking with Per-Architecture Calibration for
> Sand-Boil Segmentation in Earthen Levees.**
> Padam Jung Thapa, Anav Katwal, Ayon Dey, Abdullah Bin Naeem, Steve Sloan,
> Kendall Niles, Md Tamjidul Hoque.

This repository contains the segmentation and stacking pipeline only. The
upstream generative pipeline that produced the synthetic pools consumed here
(DreamBooth-LoRA, multi-ControlNet, soft-mask inpainting) is released with the
companion generation paper.

---

## What this implements

Two methodological contributions, both in `scripts/stack_kfold.py`:

1. **Leak-free per-fold synthetic filter.** Every synthetic image carries a
   `source_image_id` pointing at the real photograph it descends from. A
   synthetic image is admitted to fold *f*'s training pool only if its real
   parent is in fold *f*'s training split. Without this, a model can be trained
   on close relatives of the images it is later scored on.
2. **Per-architecture temperature calibration.** One temperature scalar per
   architecture, fitted on out-of-fold predictions, applied before the per-pixel
   meta-learner combines the five members. Uncalibrated stacking lets the
   over-confident backbones dominate the output.

Headline numbers on the 51-image held-out real test set: best single model
0.648 IoU (against 0.558 for the reproduced SandBoilNet baseline); the
calibrated five-member stack reaches 0.653, a real but modest gain that lies
within the test-set bootstrap interval.

---

## Layout

```
scripts/
  train_segmenter.py                 per-architecture training driver
  stack_kfold.py                     fold construction, leak-free filter,
                                     OOF cube, temperature fitting, meta-learner
  attn_mods.py                       scSE / Texture-SE / Atrous-SE skip attention
  models_ritnet.py                   compact DenseNet-U-Net backbone

  stack_enhanced.py                  stacking run: texture-diverse member set
  stack_best.py                      stacking run: best-levers configuration
  stack_matrix_metrics.py            multi-metric evaluator for the stacking matrix
  nested_stack.py                    nested CV variant
  meta_grid.py                       combiner-by-design grid
  meta_sweep.py                      meta-learner sweep over an OOF cube
  retrain_degenerate_folds.py        fold-model health screen

  fair_operating_points.py           leak-free OOF-tuned operating point
  tune_threshold.py                  OOF threshold tuning
  boundary_iou_diag.py               boundary tolerance + IoU bootstrap CIs
  tta_eval.py                        test-time augmentation on the champion

  sam_zeroshot.py                    zero-shot SAM 2.1 baseline
  make_copypaste_pool.py             copy-paste augmentation baseline
  score_negatives_with_sandboilnet.py  confusion scoring for hard negatives
  build_per_generator_pools.sh       per-generator source-tagged pools
  select_variations.py               quality/diversity selector for synthetic pools
  predict_champion_masks.py          inference with the champion segmenter

figures/                             every figure in the paper, regenerated
                                     from the released cubes and manifests
```

---

## Configuration

Paths are read from the environment. Set these before running anything:

| Variable | Meaning | Default |
| --- | --- | --- |
| `SEG_DATA` | dataset root, containing `train/{images,masks}` and `test/{images,masks}` | author's layout |
| `STACK_ROOT` | directory holding the per-fold model outputs and OOF cubes | author's layout |

The repository root itself is resolved relative to each script's own location,
so a clone works from anywhere. The remaining absolute paths in the sources are
dataset and output locations, which you must point at your own copy of the data
in any case (see *Data* below).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export SEG_DATA=/path/to/sandboil_data
```

`train/` must hold 204 image/mask pairs and `test/` 51. The out-of-fold cubes
are built against a 204-length index, so a different split will not align.

---

## Reproducing the paper

```bash
# 1. train one architecture (roughly 4 min on an H100 NVL)
python scripts/train_segmenter.py --arch UnetPlusPlus --encoder efficientnet-b4 \
    --out outputs/seg/unetpp_effb4

# 2. full five-fold, five-architecture cross-validation with the leak-free
#    filter, calibration, and stacking (roughly 1.7 h for all 25 trainings)
python scripts/stack_kfold.py --aug-dir /path/to/source_tagged_synth

# 3. evaluate the stacking matrix
python scripts/stack_matrix_metrics.py

# 4. regenerate the paper figures from the resulting cubes
python figures/build_results_figs.py
```

Every reported number is determined by three identifiers: the fold partition
seed (fixed at 42), the per-architecture initialisation seed, and the
`source_image_id` admission list of each fold. All three are written to disk by
`stack_kfold.py`, so the leak-free filter can be audited after the fact rather
than taken on trust.

---

## Data

The real sand-boil photographs are derived from the U.S. Army Corps of
Engineers levee-inspection archive and are **not redistributed here**, as their
redistribution is subject to that archive's terms of use. The pixel-level
binary masks produced by the authors are released under
**CC BY 4.0**, on the same terms as the group's earlier public levee-defect
datasets on IEEE DataPort.

## Licence

Code: MIT (see `LICENSE`). Author-produced masks: CC BY 4.0. Third-party model
weights retain their own licences.
