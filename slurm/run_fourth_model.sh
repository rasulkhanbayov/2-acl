#!/bin/bash
#SBATCH -J rendereq_m4
#SBATCH -o m4_%j.out
#SBATCH -e m4_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64000MB
#SBATCH -A <account>
#SBATCH -q <qos>
#SBATCH -t 2-00:00:00
#
# Fourth model (2026-11-27 claim-evidence audit, M7): a 2025 model from outside the Qwen and
# InternVL families, run on the full post-fix pool in bf16 with baselines B1-B6.
#
# Default model: google/gemma-3-12b-it (Google, 2025, ~24 GB in bf16). It is GATED on the
# Hugging Face Hub: accept its license with your HF account first, then make a token visible
# to the job, e.g.   export HF_TOKEN=<your token>; sbatch run_fourth_model.sh
# (sbatch passes the environment through). Nothing is written to disk.
# Override the model with   FOURTH_MODEL=<hub id> sbatch run_fourth_model.sh
# Ungated alternative from another family: ibm-granite/granite-vision-3.3-2b.
#
# The model goes through rendereq_infer.py's new generic image-text-to-text path
# (AutoModelForImageTextToText + the processor's own chat template), which has not yet run on
# a GPU. A smoke gate therefore runs 7 instances first and aborts unless >= 90% of answers parse.
#
# Outputs (merge with python3 merge_pools.py --models m4):
#   results/r2_{v4,v5,v6}_unch_m4/   unchanged instances, original images
#   results/r2_{v4,v5,v6}_fixed_m4/  changed instances, fixed images
set -euo pipefail
cd "${REPO_ROOT:?export REPO_ROOT=/path/to/this/repository before sbatch}"
module load cuda12.1/toolkit/12.1.1
export HF_HOME="$HOME/hf_cache"
mkdir -p "$HF_HOME"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
# Gemma 3's image-token attention mask needs torch>=2.6 (transformers raises otherwise; job
# 484077's smoke gate caught it). rendereq_m4 = clone of rendereq + torch 2.6.0, 2026-11-28.
conda activate "${M4_ENV:-rendereq_m4}"
python -c "import torch, transformers; print('[env]', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())"

MODEL="${FOURTH_MODEL:-google/gemma-3-12b-it}"
MKEY="m4"
echo "Fourth model: $MODEL"

# ---- smoke gate -----------------------------------------------------------------------------
SMOKE="results/r2_smoke_${MKEY}"; mkdir -p "$SMOKE"
rm -f "$SMOKE/seed0.jsonl"
python rendereq_infer.py --manifest data/rendeq_v4/manifest_unchanged.jsonl --img-dir data/rendeq_v4/images \
  --model "$MODEL" --out "$SMOKE/seed0.jsonl" --seed 0 --backend hf --n 7 2>&1 | tee "$SMOKE/run.log"
python - "$SMOKE/seed0.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = sum(r["parsed_answer"] != "__UNPARSEABLE__" for r in rows)
distinct = len({r["parsed_answer"] for r in rows})
print(f"[smoke] {ok}/{len(rows)} parsed, {distinct} distinct answers; sample raw: {rows[0].get('raw_output','')[:120]!r}")
if not rows or ok / len(rows) < 0.9 or distinct < 3:
    sys.exit("[smoke] FAILED: fix the prompt/parse path for this model before the full run")
EOF

run_set () {      # $1 key  $2 manifest  $3 image dir
  local KEY="$1" MANIFEST="$2" IMGDIR="$3"
  local OUT_DIR="results/r2_${KEY}_${MKEY}"; mkdir -p "$OUT_DIR"
  local PRED="$OUT_DIR/seed0.jsonl" BL="$OUT_DIR/baselines_seed0.jsonl" SCORED="$OUT_DIR/seed0_scored_full.jsonl"
  [ -s "$PRED" ] || python rendereq_infer.py --manifest "$MANIFEST" --img-dir "$IMGDIR" --model "$MODEL" \
      --out "$PRED" --seed 0 --backend hf 2>&1 | tee "$OUT_DIR/run_seed0.log"
  [ -s "$BL" ] || python rendereq_baselines.py --predictions "$PRED" --manifest "$MANIFEST" --img-dir "$IMGDIR" \
      --model "$MODEL" --out "$BL" --backend hf 2>&1 | tee "$OUT_DIR/run_baselines.log"
  [ -s "$SCORED" ] || python score_predictions.py --predictions "$PRED" --manifest "$MANIFEST" \
      --baselines "$BL" --out "$SCORED"
}
for v in v4 v5 v6; do
  run_set "${v}_unch"  "data/rendeq_${v}/manifest_unchanged.jsonl"     "data/rendeq_${v}/images"
  run_set "${v}_fixed" "data/rendeq_${v}_fixed/manifest_changed.jsonl" "data/rendeq_${v}_fixed/images"
done
echo "Fourth model complete ($MODEL). Next (CPU, local): python3 merge_pools.py --models m4"
