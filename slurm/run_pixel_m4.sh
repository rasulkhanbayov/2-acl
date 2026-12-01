#!/bin/bash
#SBATCH -J rendereq_pix4
#SBATCH -o pix_m4_%j.out
#SBATCH -e pix_m4_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64000MB
#SBATCH -A <account>
#SBATCH -q <qos>
#SBATCH -t 1-00:00:00
#
# Pixel-augmentation control arm for the fourth model (2026-11-28, user decision: the fourth
# model appears everywhere, including the exact-vs-pixel comparison). Same sets as part C of
# run_rerun_bf16.sh: 8 standard pixel augmentations of rendering 0, inference + scoring only.
#   results/r2_{v4,v5,v6}_aug_unch_m4/   unchanged instances
#   results/r2_{v4,v5,v6}_fixed_aug_m4/  changed instances
# Runs in rendereq_m4 (rendereq + torch 2.6, needed by Gemma 3). Gemma is gated, so export
# HF_TOKEN before sbatch (nothing is written to disk). Steps whose output exists are skipped.
# Afterwards (CPU, local): python3 merge_pools.py --models m4
set -euo pipefail
cd "${REPO_ROOT:?export REPO_ROOT=/path/to/this/repository before sbatch}"
module load cuda12.1/toolkit/12.1.1
export HF_HOME="$HOME/hf_cache"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "${M4_ENV:-rendereq_m4}"
python -c "import torch, transformers; print('[env]', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())"

MODEL="${FOURTH_MODEL:-google/gemma-3-12b-it}"
MKEY="m4"

run_set () {      # $1 key  $2 manifest  $3 image dir
  local KEY="$1" MANIFEST="$2" IMGDIR="$3"
  local OUT_DIR="results/r2_${KEY}_${MKEY}"; mkdir -p "$OUT_DIR"
  local PRED="$OUT_DIR/seed0.jsonl" SCORED="$OUT_DIR/seed0_scored_full.jsonl"
  if [ ! -s "$PRED" ]; then
    python rendereq_infer.py --manifest "$MANIFEST" --img-dir "$IMGDIR" --model "$MODEL" \
      --out "$PRED" --seed 0 --backend hf 2>&1 | tee "$OUT_DIR/run_seed0.log"
    if grep -q "\[4-bit\]" "$OUT_DIR/run_seed0.log"; then echo "FATAL: 4-bit loading"; exit 3; fi
  else
    echo "[skip] $PRED"
  fi
  [ -s "$SCORED" ] || python score_predictions.py --predictions "$PRED" --manifest "$MANIFEST" --out "$SCORED"
}
run_set "v4_aug_unch"  "data/rendeq_v4_augcontrol/manifest_unchanged.jsonl" "data/rendeq_v4_augcontrol/images"
run_set "v4_fixed_aug" "data/rendeq_v4_fixed_augcontrol/manifest.jsonl"     "data/rendeq_v4_fixed_augcontrol/images"
for v in v5 v6; do
  run_set "${v}_aug_unch"  "data/rendeq_${v}_augcontrol/manifest.jsonl"       "data/rendeq_${v}_augcontrol/images"
  run_set "${v}_fixed_aug" "data/rendeq_${v}_fixed_augcontrol/manifest.jsonl" "data/rendeq_${v}_fixed_augcontrol/images"
done
echo "Pixel arm complete for $MODEL. Next (CPU, local): python3 merge_pools.py --models m4"
