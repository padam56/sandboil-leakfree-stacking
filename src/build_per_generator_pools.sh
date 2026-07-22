#!/bin/bash
# Build a SEPARATE source-tagged manifest+pool for EACH generator, using the
# SAME selector (scripts/select_variations.py) that produced data/augmented_mix2.
#
# Each generator gets its OWN output dir (data/synth_V1 ... data/synth_maskcn),
# each with images/, masks/, manifest.jsonl. The manifest's "source" field is the
# real-parent id (img_(N)) that stack_kfold's leak-safe filter keys on.
#
# IMPORTANT: only the per-source-DIRECTORY layout (data/augmented_v3/img_(N)/...)
# tags the source correctly, because collect_pool reads the parent dir name.
# Flat-file pools (preset_eval/*, maskcn_eval/images) collapse every candidate to
# source="img" (stem.split('_')[0]) -> they would BREAK leak-safety. Generate each
# generator's candidates into the per-source-dir layout before selecting.
#
# Usage: each generator independently. Pass the per-generator candidate root that
# is laid out as <root>/img_(N)/<var>.png  +  <var>_predicted_mask.png siblings.
set -euo pipefail
cd /home/pthapa/Dreambooth
source /home/pthapa/dl_venv/bin/activate
export HF_HOME=/home/pthapa/hf_cache

KEEP=${KEEP:-375}          # per-generator budget (FPS within the generator)
CAP=${CAP:-3}              # per-real-source cap
SEL=scripts/select_variations.py

# label : candidate-root (per-source-dir layout) : img_glob : mask_hint(same-dir suffix)
build () {   # $1=label  $2=root  $3=outdir
  python "$SEL" \
    --pools "$1:$2:img_*/*.png:_predicted_mask.png" \
    --keep "$KEEP" --per-source-cap "$CAP" --require-mask \
    --out "data/$3"
}

case "${1:?usage: build_per_generator_pools.sh <V1|V2|V3|V4|maskcn>}" in
  V1)     build V1     outputs/sdxl_synth_v1   synth_V1 ;;
  V2)     build V2     outputs/sdxl_synth_v2   synth_V2 ;;
  V3)     build V3     data/augmented_v3       synth_V3 ;;   # existing per-source-dir pool
  V4)     build V4     outputs/sdxl_synth_v4   synth_V4 ;;
  maskcn) build MaskCN outputs/maskcn_synth    synth_maskcn ;;
  *) echo "unknown generator $1"; exit 2 ;;
esac
