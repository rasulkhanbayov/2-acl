#!/bin/bash
#SBATCH -J rendereq_bf16
#SBATCH -o rerun_bf16_%j.out
#SBATCH -e rerun_bf16_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48000MB
#SBATCH -A <account>
#SBATCH -q <qos>
#SBATCH -t 1-00:00:00
#
# Post-audit re-run (2026-11-27). SUPERSEDES run_answerability_rerun.sh -- do not run that one.
#
# Why: (1) the answerability fix changed 502 of 1050 instances; (2) the method audit found that
# Qwen2.5-VL-7B and InternVL2-8B ran main inference in 4-bit NF4 while every fixed-image baseline
# (B2-B6, the B3 self-consistency samples, semantic entropy) ran in bf16, because
# rendereq_baselines.py has no 4-bit flag. Decision: everything in bf16. 3B was always bf16.
#
# One job per model, all in bf16:
#   A. changed instances (all models):  infer + baselines B1-B6 + score
#        data/rendeq_{v4,v5,v6}_fixed/manifest_changed.jsonl  -> results/r2_{v}_fixed_{m}/
#   B. unchanged instances (7b, internvl only; 3b's existing runs are already bf16):
#        infer in bf16 + score against the EXISTING bf16 baselines file
#        data/rendeq_{v}/manifest_unchanged.jsonl              -> results/r2_{v}_unch_{m}/
#   C. pixel-augmentation arms (infer + score; no baselines needed):
#        v4 unchanged (7b, internvl): data/rendeq_v4_augcontrol/manifest_unchanged.jsonl
#        v4 changed (all):            data/rendeq_v4_fixed_augcontrol/manifest.jsonl
#        v5, v6 unchanged + changed:  data/rendeq_{v5,v6}{,_fixed}_augcontrol/manifest.jsonl
#                                     -> results/r2_{v}_aug_unch_{m}/, results/r2_{v}_fixed_aug_{m}/
# Afterwards (CPU, local): python3 merge_pools.py  -> results/{v}_{m}_merged/ etc.
#
# Usage (from inside slurm/):
#   sbatch run_rerun_bf16.sh 3b
#   sbatch run_rerun_bf16.sh 7b
#   sbatch run_rerun_bf16.sh internvl
# Rough cost: 3b ~3 GPU-h, 7b and internvl ~4-5 GPU-h each. Every step is skipped if its output
# already exists, so a killed job can be resubmitted.
set -euo pipefail
cd "${REPO_ROOT:?export REPO_ROOT=/path/to/this/repository before sbatch}"
module load cuda12.1/toolkit/12.1.1
export HF_HOME="$HOME/hf_cache"
mkdir -p "$HF_HOME"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendereq

MKEY="${1:?usage: sbatch run_rerun_bf16.sh 3b|7b|internvl}"
case "$MKEY" in
  3b)       MODEL="Qwen/Qwen2.5-VL-3B-Instruct" ;;
  7b)       MODEL="Qwen/Qwen2.5-VL-7B-Instruct" ;;
  internvl) MODEL="OpenGVLab/InternVL2-8B" ;;
  *) echo "unknown model key $MKEY"; exit 2 ;;
esac

check_bf16 () {   # abort if the engine reports 4-bit loading
  if grep -q "\[4-bit\]" "$1"; then echo "FATAL: $1 shows 4-bit loading; this run must be bf16"; exit 3; fi
}

run_set () {      # $1 key  $2 manifest  $3 image dir  $4 baselines: yes | no | <existing baselines file>
  local KEY="$1" MANIFEST="$2" IMGDIR="$3" BLMODE="$4"
  local OUT_DIR="results/r2_${KEY}_${MKEY}"
  mkdir -p "$OUT_DIR"
  local PRED="${OUT_DIR}/seed0.jsonl" BLARG="" SCORED="${OUT_DIR}/seed0_scored_full.jsonl"
  if [ ! -s "$PRED" ]; then
    echo "=== [infer bf16] $MODEL on $KEY ==="
    python rendereq_infer.py --manifest "$MANIFEST" --img-dir "$IMGDIR" --model "$MODEL" \
      --out "$PRED" --seed 0 --backend hf 2>&1 | tee "${OUT_DIR}/run_seed0.log"
    check_bf16 "${OUT_DIR}/run_seed0.log"
  else
    echo "[skip] $PRED"
  fi
  if [ "$BLMODE" = "yes" ]; then
    local BL="${OUT_DIR}/baselines_seed0.jsonl"
    if [ ! -s "$BL" ]; then
      echo "=== [baselines B1-B6, bf16] $MODEL on $KEY ==="
      python rendereq_baselines.py --predictions "$PRED" --manifest "$MANIFEST" --img-dir "$IMGDIR" \
        --model "$MODEL" --out "$BL" --backend hf 2>&1 | tee "${OUT_DIR}/run_baselines.log"
      check_bf16 "${OUT_DIR}/run_baselines.log"
    else
      echo "[skip] $BL"
    fi
    BLARG="--baselines $BL"
  elif [ "$BLMODE" != "no" ]; then
    BLARG="--baselines $BLMODE"
  fi
  if [ ! -s "$SCORED" ]; then
    echo "=== [score] $MODEL on $KEY ==="
    python score_predictions.py --predictions "$PRED" --manifest "$MANIFEST" $BLARG --out "$SCORED"
  else
    echo "[skip] $SCORED"
  fi
}

# A. changed instances
for v in v4 v5 v6; do
  run_set "${v}_fixed" "data/rendeq_${v}_fixed/manifest_changed.jsonl" "data/rendeq_${v}_fixed/images" yes
done
# B. unchanged instances, bf16 (7b and internvl only)
if [ "$MKEY" != "3b" ]; then
  for v in v4 v5 v6; do
    run_set "${v}_unch" "data/rendeq_${v}/manifest_unchanged.jsonl" "data/rendeq_${v}/images" \
      "results/${v}_${MKEY}/baselines_seed0.jsonl"
  done
fi
# C. pixel-augmentation arms
if [ "$MKEY" != "3b" ]; then
  run_set "v4_aug_unch" "data/rendeq_v4_augcontrol/manifest_unchanged.jsonl" "data/rendeq_v4_augcontrol/images" no
fi
run_set "v4_fixed_aug" "data/rendeq_v4_fixed_augcontrol/manifest.jsonl" "data/rendeq_v4_fixed_augcontrol/images" no
for v in v5 v6; do
  run_set "${v}_aug_unch"  "data/rendeq_${v}_augcontrol/manifest.jsonl"       "data/rendeq_${v}_augcontrol/images" no
  run_set "${v}_fixed_aug" "data/rendeq_${v}_fixed_augcontrol/manifest.jsonl" "data/rendeq_${v}_fixed_augcontrol/images" no
done
echo "bf16 re-run complete for $MKEY. Next (CPU, local): python3 merge_pools.py"
