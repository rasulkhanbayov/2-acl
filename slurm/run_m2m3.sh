#!/bin/bash
#SBATCH -J rendereq_m2m3
#SBATCH -o m2m3_%j.out
#SBATCH -e m2m3_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64000MB
#SBATCH -A <account>
#SBATCH -q <qos>
#SBATCH -t 2-00:00:00
#
# Red-flag experiments m3 and m2 (2026-12-04), one job per model, bf16, same prompts and parser as the main runs.
#   m3  token-level aggregation (TTAug, Kaya et al. 2026): the 8 views decoded jointly, averaged next-token
#       probabilities, greedy. Views = the 8 re-renderings (results/tl_{v}_{model}.jsonl) and the 8 mild
#       pixel augmentations of rendering 0 (results/tlpx_{v}_{model}.jsonl). A 5-instance identity check runs
#       first (8 copies of one image must reproduce plain greedy decoding); if it fails, m3 is skipped and m2
#       still runs.
#   m2  the out-of-style split on the paper's own instances (build_oos_paired.py): main inference + scoring on
#       data/rendeq_{v}_oosin (dark theme held out) and data/rendeq_{v}_oosout (dark theme only)
#       -> results/{oosin,oosout}_{v}_{model}/seed0.jsonl, seed0_scored_full.jsonl
# Usage (from inside slurm/, with REPO_ROOT exported):  sbatch run_m2m3.sh 3b|7b|internvl|m4
#                                     sbatch --mem=96000MB run_m2m3.sh q32
#                                     sbatch --mem=96000MB run_m2m3.sh ex     (optional, EXAONE, after run_exaone.sh)
# On an H200:  sbatch -p <h200 partition> -A <account> -q <qos> run_m2m3.sh <model>
# Resubmitting skips every step whose output is complete. Never run two copies for the same model at once.
set -euo pipefail
cd "${REPO_ROOT:?export REPO_ROOT=/path/to/this/repository before sbatch}"
module load cuda12.1/toolkit/12.1.1 2>/dev/null || echo "[env] cuda12.1 module not available here, using the CUDA runtime bundled with torch"
export HF_HOME="$HOME/hf_cache"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
source "$HOME/miniconda3/etc/profile.d/conda.sh"

MKEY="${1:?usage: sbatch run_m2m3.sh 3b|7b|internvl|m4|q32|ex}"
case "$MKEY" in
  3b)       MODEL="Qwen/Qwen2.5-VL-3B-Instruct";  conda activate rendereq ;;
  7b)       MODEL="Qwen/Qwen2.5-VL-7B-Instruct";  conda activate rendereq ;;
  internvl) MODEL="OpenGVLab/InternVL2-8B";       conda activate rendereq ;;
  m4)       MODEL="${FOURTH_MODEL:-google/gemma-3-12b-it}"; conda activate "${M4_ENV:-rendereq_m4}"
            [ -n "${HF_TOKEN:-}" ] || export HF_HUB_OFFLINE=1 ;;    # gated; run from the cache without a token
  q32)      MODEL="${BIG_MODEL:-Qwen/Qwen2.5-VL-32B-Instruct}"; conda activate rendereq ;;
  ex)       MODEL="LGAI-EXAONE/EXAONE-4.5-33B"; conda activate rendereq_m4 ;;     # optional, after run_exaone.sh
  *) echo "unknown model key $MKEY"; exit 2 ;;
esac
python -c "import torch, transformers; print('[env]', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

rows () { [ -f "$1" ] && wc -l < "$1" || echo 0; }
FAIL=0

# ---- m3: token-level aggregation ----------------------------------------------------------------------------
if python compute_token_agg.py --manifest data/rendeq_v4_merged/manifest.jsonl --model "$MODEL" \
     --out /dev/null --views rerender --smoke 5 2>&1 | tee "results/tl_smoke_${MKEY}.log"; then
  for v in v4 v5 v6; do
    for kind in tl tlpx; do
      if [ "$kind" = tl ]; then MAN="data/rendeq_${v}_merged/manifest.jsonl"; VIEWS=rerender
      else MAN="data/rendeq_${v}_aug_merged/manifest.jsonl"; VIEWS=pixel; fi
      OUT="results/${kind}_${v}_${MKEY}.jsonl"
      [ "$(rows "$OUT")" -eq 350 ] && { echo "[skip] $OUT"; continue; }
      python compute_token_agg.py --manifest "$MAN" --model "$MODEL" --out "$OUT" --views "$VIEWS" \
        2>&1 | tee -a "results/${kind}_${v}_${MKEY}.log" || echo "[m3] $OUT: run exited with an error (m2 still runs)"
      [ "$(rows "$OUT")" -eq 350 ] || { echo "FATAL: $OUT has $(rows "$OUT") rows, expected 350"; FAIL=1; }
    done
  done
else
  echo "m3 identity check FAILED for $MKEY: token aggregation skipped, see results/tl_smoke_${MKEY}.log"; FAIL=1
fi

# ---- m2: out-of-style split ----------------------------------------------------------------------------------
for v in v4 v5 v6; do
  for t in oosin oosout; do
    D="results/${t}_${v}_${MKEY}"; mkdir -p "$D"; MAN="data/rendeq_${v}_${t}/manifest.jsonl"; IMG="data/rendeq_${v}_${t}/images"
    if [ "$(rows "$D/seed0.jsonl")" -ne 2800 ]; then
      python rendereq_infer.py --manifest "$MAN" --img-dir "$IMG" --model "$MODEL" --out "$D/seed0.jsonl" \
        --seed 0 --backend hf 2>&1 | tee "$D/run_seed0.log"
      if grep -q "\[4-bit\]" "$D/run_seed0.log"; then echo "FATAL: 4-bit loading"; exit 3; fi
    else
      echo "[skip] $D/seed0.jsonl"
    fi
    [ "$(rows "$D/seed0.jsonl")" -eq 2800 ] || { echo "FATAL: $D/seed0.jsonl has $(rows "$D/seed0.jsonl") rows"; FAIL=1; continue; }
    python score_predictions.py --predictions "$D/seed0.jsonl" --manifest "$MAN" --out "$D/seed0_scored_full.jsonl" \
      2>&1 | tail -5
  done
done
[ "$FAIL" -eq 0 ] && echo "m2 + m3 complete for $MKEY ($MODEL)." || { echo "m2/m3 finished WITH FAILURES for $MKEY"; exit 4; }
