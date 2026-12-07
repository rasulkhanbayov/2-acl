#!/bin/bash
#SBATCH -J rendereq_ex
#SBATCH -o ex_%j.out
#SBATCH -e ex_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96000MB
#SBATCH -A <account>
#SBATCH -q <qos>
#SBATCH -t 2-00:00:00
#
# Red-flag m4 (2026-12-04): a model from a fourth family, released in 2026, on the paper's pools.
# Model: LGAI-EXAONE/EXAONE-4.5-33B (LG AI Research, April 2026; EXAONE language model + its own vision
# encoder, 33B; ungated; EXAONE model license, research use). Native in transformers >= 5.8 (envs have
# 5.14.1). bf16 on one A100 80 GB, about 66 GB of weights (about 66 GB download into $HF_HOME on first run).
# It reasons by default; rendereq_infer.py passes enable_thinking=False for EXAONE (non-reasoning mode),
# so it answers the same one-line prompts as every other model. Model key: ex.
#
# Stages (each resumable; steps with complete outputs are skipped):
#   main    smoke gate, then main inference + baselines B1-B5 + scoring on the unchanged and fixed instances
#           -> results/r2_{v}_unch_ex/, results/r2_{v}_fixed_ex/
#   pixel   the mild pixel-augmentation arm -> results/r2_{v}_aug_unch_ex/, results/r2_{v}_fixed_aug_ex/
#   ptrue   needs main and pixel: merge_pools.py --models ex, then P(True) with the question on all 8 renderings
#           -> results/{v}_ex_merged/, results/{v}_aug_ex_merged/, results/a3_{v}_ex.jsonl
# Usage (from inside slurm/, with REPO_ROOT exported):
#   J1=$(sbatch --parsable run_exaone.sh main); J2=$(sbatch --parsable run_exaone.sh pixel)
#   sbatch --dependency=afterok:$J1:$J2 run_exaone.sh ptrue
#   sbatch run_exaone.sh retry      (2026-12-06, after ptrue: long outputs at 256 tokens -> model key ex256)
set -euo pipefail
cd "${REPO_ROOT:?export REPO_ROOT=/path/to/this/repository before sbatch}"
module load cuda12.1/toolkit/12.1.1 2>/dev/null || echo "[env] cuda12.1 module not available here, using the CUDA runtime bundled with torch"
export HF_HOME="$HOME/hf_cache"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "${EX_ENV:-rendereq_m4}"          # rendereq + torch 2.6 (transformers 5.14.1)
python -c "import torch, transformers; print('[env]', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL="${FAMILY4_MODEL:-LGAI-EXAONE/EXAONE-4.5-33B}"; MKEY="ex"
STAGE="${1:?usage: sbatch run_exaone.sh main|pixel|ptrue|retry}"
rows () { [ -f "$1" ] && wc -l < "$1" || echo 0; }
nlines () { wc -l < "$1"; }

case "$STAGE" in
main)
  SMOKE="results/r2_smoke_${MKEY}"; mkdir -p "$SMOKE"; rm -f "$SMOKE/seed0.jsonl"
  python rendereq_infer.py --manifest data/rendeq_v4/manifest_unchanged.jsonl --img-dir data/rendeq_v4/images \
    --model "$MODEL" --out "$SMOKE/seed0.jsonl" --seed 0 --backend hf --n 7 2>&1 | tee "$SMOKE/run.log"
  if grep -q "\[4-bit\]" "$SMOKE/run.log"; then echo "FATAL: 4-bit loading"; exit 3; fi
  python - "$SMOKE/seed0.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = sum(r["parsed_answer"] != "__UNPARSEABLE__" for r in rows)
think = sum("<think>" in r.get("raw_output", "") or "</think>" in r.get("raw_output", "") for r in rows)
distinct = len({r["parsed_answer"] for r in rows})
print(f"[smoke] {ok}/{len(rows)} parsed, {distinct} distinct, {think} with thinking tags; sample raw: {rows[0].get('raw_output','')[:120]!r}")
if not rows or ok / len(rows) < 0.9 or distinct < 3 or think:
    sys.exit("[smoke] FAILED: fix the prompt/parse path or the thinking switch before the full run")
EOF
  run_set () {      # $1 key  $2 manifest  $3 image dir
    local D="results/r2_${1}_${MKEY}"; mkdir -p "$D"
    local N=$(( $(nlines "$2") * 8 ))
    if [ "$(rows "$D/seed0.jsonl")" -ne "$N" ]; then
      python rendereq_infer.py --manifest "$2" --img-dir "$3" --model "$MODEL" --out "$D/seed0.jsonl" --seed 0 --backend hf \
        2>&1 | tee "$D/run_seed0.log"
      if grep -q "\[4-bit\]" "$D/run_seed0.log"; then echo "FATAL: 4-bit loading"; exit 3; fi
    fi
    [ "$(rows "$D/seed0.jsonl")" -eq "$N" ] || { echo "FATAL: $D/seed0.jsonl incomplete"; exit 4; }
    [ "$(rows "$D/baselines_seed0.jsonl")" -eq "$(nlines "$2")" ] || python rendereq_baselines.py --predictions "$D/seed0.jsonl" \
        --manifest "$2" --img-dir "$3" --model "$MODEL" --out "$D/baselines_seed0.jsonl" --backend hf 2>&1 | tee "$D/run_baselines.log"
    python score_predictions.py --predictions "$D/seed0.jsonl" --manifest "$2" --baselines "$D/baselines_seed0.jsonl" \
      --out "$D/seed0_scored_full.jsonl" 2>&1 | tail -3
  }
  for v in v4 v5 v6; do
    run_set "${v}_unch"  "data/rendeq_${v}/manifest_unchanged.jsonl"     "data/rendeq_${v}/images"
    run_set "${v}_fixed" "data/rendeq_${v}_fixed/manifest_changed.jsonl" "data/rendeq_${v}_fixed/images"
  done
  echo "Stage main complete for $MODEL." ;;
pixel)
  pix_set () {
    local D="results/r2_${1}_${MKEY}"; mkdir -p "$D"
    local N=$(( $(nlines "$2") * 8 ))
    if [ "$(rows "$D/seed0.jsonl")" -ne "$N" ]; then
      python rendereq_infer.py --manifest "$2" --img-dir "$3" --model "$MODEL" --out "$D/seed0.jsonl" --seed 0 --backend hf \
        2>&1 | tee "$D/run_seed0.log"
      if grep -q "\[4-bit\]" "$D/run_seed0.log"; then echo "FATAL: 4-bit loading"; exit 3; fi
    fi
    [ "$(rows "$D/seed0.jsonl")" -eq "$N" ] || { echo "FATAL: $D/seed0.jsonl incomplete"; exit 4; }
    python score_predictions.py --predictions "$D/seed0.jsonl" --manifest "$2" --out "$D/seed0_scored_full.jsonl" 2>&1 | tail -3
  }
  pix_set "v4_aug_unch"  "data/rendeq_v4_augcontrol/manifest_unchanged.jsonl" "data/rendeq_v4_augcontrol/images"
  pix_set "v4_fixed_aug" "data/rendeq_v4_fixed_augcontrol/manifest.jsonl"     "data/rendeq_v4_fixed_augcontrol/images"
  for v in v5 v6; do
    pix_set "${v}_aug_unch"  "data/rendeq_${v}_augcontrol/manifest.jsonl"       "data/rendeq_${v}_augcontrol/images"
    pix_set "${v}_fixed_aug" "data/rendeq_${v}_fixed_augcontrol/manifest.jsonl" "data/rendeq_${v}_fixed_augcontrol/images"
  done
  echo "Stage pixel complete for $MODEL." ;;
ptrue)
  python merge_pools.py --models "$MKEY"
  for v in v4 v5 v6; do
    python compute_ptrue_all.py --predictions "results/${v}_${MKEY}_merged/seed0.jsonl" \
      --manifest "data/rendeq_${v}_merged/manifest.jsonl" --model "$MODEL" --out "results/a3_${v}_${MKEY}.jsonl" \
      2>&1 | tee -a "results/a3_${v}_${MKEY}.log"
    [ "$(rows "results/a3_${v}_${MKEY}.jsonl")" -eq 350 ] || { echo "FATAL: a3_${v}_${MKEY} incomplete"; exit 4; }
  done
  echo "Stage ptrue complete for $MODEL. Analysis (CPU, local): MODELS=\"7b 3b internvl m4 q32 ex\" ..." ;;
retry)
  # 2026-12-06: EXAONE writes out its working on multi-value arithmetic questions and hits the 64-token cap
  # (pool parse rate 94.6%). Regenerate only the long outputs at 256 tokens; under greedy decoding this equals a
  # full 256-token run (retry_truncated.py checks each new output against the stored one). Originals stay in
  # results/{v}_ex_merged and results/{v}_aug_ex_merged; the 256-token pools are model key ex256.
  # Baselines B2-B5 are copied unchanged from the 64-token run; P(True) is recomputed on the new answers.
  for v in v4 v5 v6; do
    for arm in main aug; do
      if [ "$arm" = main ]; then SRC="results/${v}_${MKEY}_merged"; DST="results/${v}_${MKEY}256_merged"; MAN="data/rendeq_${v}_merged/manifest.jsonl"
      else SRC="results/${v}_aug_${MKEY}_merged"; DST="results/${v}_aug_${MKEY}256_merged"; MAN="data/rendeq_${v}_aug_merged/manifest.jsonl"; fi
      mkdir -p "$DST"
      if [ "$(rows "$DST/seed0.jsonl")" -ne "$(rows "$SRC/seed0.jsonl")" ]; then
        python retry_truncated.py --predictions "$SRC/seed0.jsonl" --manifest "$MAN" --model "$MODEL" \
          --out "$DST/seed0.jsonl" --max-new-tokens 256 2>&1 | tee -a "$DST/retry.log"
      else
        echo "[skip] $DST/seed0.jsonl"
      fi
      [ "$(rows "$DST/seed0.jsonl")" -eq "$(rows "$SRC/seed0.jsonl")" ] || { echo "FATAL: $DST/seed0.jsonl incomplete"; exit 4; }
      if [ "$arm" = main ]; then
        cp "$SRC/baselines_seed0.jsonl" "$DST/baselines_seed0.jsonl"
        python score_predictions.py --predictions "$DST/seed0.jsonl" --manifest "$MAN" --baselines "$DST/baselines_seed0.jsonl" \
          --out "$DST/seed0_scored_full.jsonl" 2>&1 | tail -3
      else
        python score_predictions.py --predictions "$DST/seed0.jsonl" --manifest "$MAN" --out "$DST/seed0_scored_full.jsonl" 2>&1 | tail -3
      fi
    done
    python compute_ptrue_all.py --predictions "results/${v}_${MKEY}256_merged/seed0.jsonl" \
      --manifest "data/rendeq_${v}_merged/manifest.jsonl" --model "$MODEL" --out "results/a3_${v}_${MKEY}256.jsonl" \
      2>&1 | tee -a "results/a3_${v}_${MKEY}256.log"
    [ "$(rows "results/a3_${v}_${MKEY}256.jsonl")" -eq 350 ] || { echo "FATAL: a3_${v}_${MKEY}256 incomplete"; exit 4; }
  done
  echo "Stage retry complete for $MODEL. Analysis (CPU, local): MODELS=\"7b 3b internvl m4 q32 ex256\" ..." ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
