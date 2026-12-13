#!/bin/bash
#SBATCH -J rendereq_e2ex
#SBATCH -o e2ex_%j.out
#SBATCH -e e2ex_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96000MB
#SBATCH -A <account>
#SBATCH -q <qos>
#SBATCH -t 2-00:00:00
#
# Answer-token check (2026-12-08): per-token log-probs for EXAONE-4.5-33B's 256-token pools, so its token
# log-probability can be scored over the answer tokens alone (as audit A2 did for the other models).
# Regenerates every row of results/{v}_ex256_merged/seed0.jsonl greedily at 256 tokens with the same prompt,
# engine and parser, and checks each output against the stored one -> results/a2_{v}_ex256_merged/seed0.jsonl.
# Same environment and model as run_exaone.sh. 8400 generations, mostly one-line answers.
# Usage (from inside slurm/, with REPO_ROOT exported):  sbatch run_e2_exaone_tokens.sh
# Resumable: a killed job can be resubmitted; finished rows are reused from the .partial files.
set -euo pipefail
cd "${REPO_ROOT:?export REPO_ROOT=/path/to/this/repository before sbatch}"
module load cuda12.1/toolkit/12.1.1 2>/dev/null || echo "[env] cuda12.1 module not available here, using the CUDA runtime bundled with torch"
export HF_HOME="$HOME/hf_cache"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "${EX_ENV:-rendereq_m4}"
python -c "import torch, transformers; print('[env]', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL="${FAMILY4_MODEL:-LGAI-EXAONE/EXAONE-4.5-33B}"
rows () { [ -f "$1" ] && wc -l < "$1" || echo 0; }

# smoke gate: the first 24 rows of v4 must reproduce and carry token log-probs (nothing is written to --out)
SM="results/a2_smoke_ex256"; mkdir -p "$SM"; rm -f "$SM/seed0.jsonl.partial"
python ex_token_logprobs.py --predictions results/v4_ex256_merged/seed0.jsonl \
  --manifest data/rendeq_v4_merged/manifest.jsonl --model "$MODEL" --out "$SM/seed0.jsonl" --n 24 2>&1 | tee "$SM/run.log"
if grep -q "\[4-bit\]" "$SM/run.log"; then echo "FATAL: 4-bit loading"; exit 3; fi

for v in v4 v5 v6; do
  SRC="results/${v}_ex256_merged/seed0.jsonl"; D="results/a2_${v}_ex256_merged"; mkdir -p "$D"
  if [ "$(rows "$D/seed0.jsonl")" -ne "$(rows "$SRC")" ]; then
    python ex_token_logprobs.py --predictions "$SRC" --manifest "data/rendeq_${v}_merged/manifest.jsonl" \
      --model "$MODEL" --out "$D/seed0.jsonl" 2>&1 | tee -a "$D/run.log"
  else
    echo "[skip] $D/seed0.jsonl"
  fi
  [ "$(rows "$D/seed0.jsonl")" -eq "$(rows "$SRC")" ] || { echo "FATAL: $D/seed0.jsonl incomplete"; exit 4; }
done
echo "E2 complete. Analysis (CPU, from the repository root):"
echo "  MODELS=\"ex256\" NB=5000 python3 analysis/analyze_e2_exaone.py"
