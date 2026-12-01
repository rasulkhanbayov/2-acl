#!/bin/bash
#SBATCH -J rendereq_32b
#SBATCH -o q32_%j.out
#SBATCH -e q32_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96000MB
#SBATCH -A <account>
#SBATCH -q <qos>
#SBATCH -t 2-00:00:00
#
# Adversarial audit A6 (2026-11-29): a larger model, Qwen2.5-VL-32B-Instruct, bf16 on one A100 80 GB
# (about 65 GB of weights, ungated, about 65 GB download into $HF_HOME on first run).
# Same pipeline and pools as every other model: unchanged + fixed instances of v4, v5, v6,
# main inference (with token log-probs for A2), baselines B1-B6, scoring.
#   results/r2_{v}_unch_q32/  and  results/r2_{v}_fixed_q32/
# Afterwards (CPU, local): python3 merge_pools.py --models q32
# A 7-instance smoke gate runs first. Steps whose output exists are skipped, so a killed job can be resubmitted.
set -euo pipefail
cd "${REPO_ROOT:?export REPO_ROOT=/path/to/this/repository before sbatch}"
module load cuda12.1/toolkit/12.1.1
export HF_HOME="$HOME/hf_cache"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendereq
python -c "import torch, transformers; print('[env]', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())"
MODEL="${BIG_MODEL:-Qwen/Qwen2.5-VL-32B-Instruct}"; MKEY="q32"

SMOKE="results/r2_smoke_${MKEY}"; mkdir -p "$SMOKE"; rm -f "$SMOKE/seed0.jsonl"
python rendereq_infer.py --manifest data/rendeq_v4/manifest_unchanged.jsonl --img-dir data/rendeq_v4/images \
  --model "$MODEL" --out "$SMOKE/seed0.jsonl" --seed 0 --backend hf --n 7 2>&1 | tee "$SMOKE/run.log"
if grep -q "\[4-bit\]" "$SMOKE/run.log"; then echo "FATAL: 4-bit loading"; exit 3; fi
python - "$SMOKE/seed0.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = sum(r["parsed_answer"] != "__UNPARSEABLE__" for r in rows)
print(f"[smoke] {ok}/{len(rows)} parsed; sample raw: {rows[0].get('raw_output','')[:100]!r}")
if not rows or ok / len(rows) < 0.9:
    sys.exit("[smoke] FAILED")
EOF

run_set () {      # $1 key  $2 manifest  $3 image dir
  local D="results/r2_${1}_${MKEY}"; mkdir -p "$D"
  [ -s "$D/seed0.jsonl" ] || python rendereq_infer.py --manifest "$2" --img-dir "$3" --model "$MODEL" \
      --out "$D/seed0.jsonl" --seed 0 --backend hf --save-token-logprobs 2>&1 | tee "$D/run_seed0.log"
  [ -s "$D/baselines_seed0.jsonl" ] || python rendereq_baselines.py --predictions "$D/seed0.jsonl" --manifest "$2" \
      --img-dir "$3" --model "$MODEL" --out "$D/baselines_seed0.jsonl" --backend hf 2>&1 | tee "$D/run_baselines.log"
  [ -s "$D/seed0_scored_full.jsonl" ] || python score_predictions.py --predictions "$D/seed0.jsonl" --manifest "$2" \
      --baselines "$D/baselines_seed0.jsonl" --out "$D/seed0_scored_full.jsonl"
}
for v in v4 v5 v6; do
  run_set "${v}_unch"  "data/rendeq_${v}/manifest_unchanged.jsonl"     "data/rendeq_${v}/images"
  run_set "${v}_fixed" "data/rendeq_${v}_fixed/manifest_changed.jsonl" "data/rendeq_${v}_fixed/images"
done
echo "32B complete ($MODEL). Next (CPU, local): python3 merge_pools.py --models q32"
