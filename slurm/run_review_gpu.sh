#!/bin/bash
#SBATCH -J rendereq_review
#SBATCH -o review_%j.out
#SBATCH -e review_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64000MB
#SBATCH -A <account>
#SBATCH -q <qos>
#SBATCH -t 1-00:00:00
#
# Review-period experiments M5, m1 and m5 (2026-12-01), one job per model, all in bf16, on the merged pools:
#   M5  B3 at temperature 1.0 (8 samples on rendering 0, B3's prompt, parser and sampling defaults)
#   m1  P(True) with the question shown, for the RM answer, on all 8 renderings
#   m5  standard verbalized confidence (answer shown), for rendering 0's answer and for the RM answer
# Output: results/rv_{v4,v5,v6}_{model}.jsonl (+ .log). Resumable: rerunning skips finished instances.
# Usage (from inside slurm/):  sbatch run_review_gpu.sh 3b|7b|internvl|m4
#                                     sbatch --mem=96000MB run_review_gpu.sh q32
# m4 (Gemma-3-12B) is gated. Without HF_TOKEN the job runs offline from a complete local cache (an online
# lookup without a token fails with 401 even for a file the repository does not have).
# On an H200 instead of an A100 (same bf16 code path, torch wheels carry their own CUDA runtime):
#   sbatch -p <h200-partition> -A <account> -q <qos> run_review_gpu.sh m4
# Never run two copies for the same model at once: both would append to the same output files.
set -euo pipefail
cd "${REPO_ROOT:?export REPO_ROOT=/path/to/this/repository before sbatch}"
module load cuda12.1/toolkit/12.1.1 2>/dev/null || echo "[env] cuda12.1 module not available here, using the CUDA runtime bundled with torch"
export HF_HOME="$HOME/hf_cache"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
source "$HOME/miniconda3/etc/profile.d/conda.sh"

MKEY="${1:?usage: sbatch run_review_gpu.sh 3b|7b|internvl|m4|q32}"
case "$MKEY" in
  3b)       MODEL="Qwen/Qwen2.5-VL-3B-Instruct";  conda activate rendereq ;;
  7b)       MODEL="Qwen/Qwen2.5-VL-7B-Instruct";  conda activate rendereq ;;
  internvl) MODEL="OpenGVLab/InternVL2-8B";       conda activate rendereq ;;
  m4)       MODEL="${FOURTH_MODEL:-google/gemma-3-12b-it}"; conda activate "${M4_ENV:-rendereq_m4}"
            # Gemma is gated and fully cached in $HF_HOME. Without a token, any online lookup (even for a file the
            # repo does not have, such as chat_template.jinja) fails with 401, so run from the cache only.
            [ -n "${HF_TOKEN:-}" ] || export HF_HUB_OFFLINE=1 ;;
  q32)      MODEL="${BIG_MODEL:-Qwen/Qwen2.5-VL-32B-Instruct}"; conda activate rendereq ;;   # submit with --mem=96000MB
  *) echo "unknown model key $MKEY"; exit 2 ;;
esac
python -c "import torch, transformers; print('[env]', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for v in v4 v5 v6; do
  LOG="results/rv_${v}_${MKEY}.log"
  python compute_review_signals.py --predictions "results/${v}_${MKEY}_merged/seed0.jsonl" \
    --manifest "data/rendeq_${v}_merged/manifest.jsonl" --model "$MODEL" \
    --out "results/rv_${v}_${MKEY}.jsonl" --seed 0 2>&1 | tee -a "$LOG"
  if grep -q "\[4-bit\]" "$LOG"; then echo "FATAL: $LOG shows 4-bit loading"; exit 3; fi
  n=$(wc -l < "results/rv_${v}_${MKEY}.jsonl")
  [ "$n" -eq 350 ] || { echo "FATAL: results/rv_${v}_${MKEY}.jsonl has $n rows, expected 350"; exit 4; }
done
grep -h "SUMMARY" results/rv_v{4,5,6}_${MKEY}.log | tail -3
echo "Review GPU experiments complete for $MKEY ($MODEL)."
