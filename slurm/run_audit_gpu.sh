#!/bin/bash
#SBATCH -J rendereq_audit
#SBATCH -o audit_%j.out
#SBATCH -e audit_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64000MB
#SBATCH -A <account>
#SBATCH -q <qos>
#SBATCH -t 2-00:00:00
#
# Adversarial-audit experiments (2026-11-29), one job per model, all in bf16:
#   A2  greedy main inference again with --save-token-logprobs     -> results/a2_{v}_{unch,fixed}_{m}/seed0.jsonl
#       (a reproduction check against the stored answers is printed after the first set)
#   A3  P(True) with the question shown, on all 8 renderings       -> results/a3_{v}_{m}.jsonl
#   A4  strong pixel-augmentation arm (infer + score)               -> results/a4_{v}_{m}/
#   R3  real-data anchor v3 (fixed horizontal-bar mapping)          -> results/r3_real_{m}/ (infer + baselines + score)
#   A5  PlotQA's own images, one per real-anchor instance           -> results/a5_orig_{m}/seed0.jsonl
# Usage (from inside slurm/):  sbatch run_audit_gpu.sh 3b|7b|internvl|m4   (q32: sbatch --mem=96000MB run_audit_gpu.sh q32)
# m4 (Gemma-3-12B) is gated: export HF_TOKEN=<token> before sbatch (nothing is written to disk).
# Every step is skipped if its output exists, so a killed job can be resubmitted.
set -euo pipefail
cd "${REPO_ROOT:?export REPO_ROOT=/path/to/this/repository before sbatch}"
module load cuda12.1/toolkit/12.1.1
export HF_HOME="$HOME/hf_cache"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
source "$HOME/miniconda3/etc/profile.d/conda.sh"

MKEY="${1:?usage: sbatch run_audit_gpu.sh 3b|7b|internvl|m4}"
case "$MKEY" in
  3b)       MODEL="Qwen/Qwen2.5-VL-3B-Instruct";  conda activate rendereq ;;
  7b)       MODEL="Qwen/Qwen2.5-VL-7B-Instruct";  conda activate rendereq ;;
  internvl) MODEL="OpenGVLab/InternVL2-8B";       conda activate rendereq ;;
  m4)       MODEL="${FOURTH_MODEL:-google/gemma-3-12b-it}"; conda activate "${M4_ENV:-rendereq_m4}" ;;
  q32)      MODEL="${BIG_MODEL:-Qwen/Qwen2.5-VL-32B-Instruct}"; conda activate rendereq ;;   # submit with --mem=96000MB
  *) echo "unknown model key $MKEY"; exit 2 ;;
esac
python -c "import torch, transformers; print('[env]', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())"
no4bit () { if grep -q "\[4-bit\]" "$1"; then echo "FATAL: $1 shows 4-bit loading"; exit 3; fi; }

# ---- A2: token log-probs (same prompts and decoding as the main runs) ----------------------------
a2_set () {   # $1 key  $2 manifest  $3 image dir
  local D="results/a2_${1}_${MKEY}"; mkdir -p "$D"
  if [ ! -s "$D/seed0.jsonl" ]; then
    python rendereq_infer.py --manifest "$2" --img-dir "$3" --model "$MODEL" --out "$D/seed0.jsonl" \
      --seed 0 --backend hf --save-token-logprobs 2>&1 | tee "$D/run.log"
    no4bit "$D/run.log"
  else echo "[skip] $D"; fi
}
# q32's main runs (run_32b.sh) already saved token log-probs on the fixed images; the analysis reads them there.
[ "$MKEY" = "q32" ] || for v in v4 v5 v6; do
  a2_set "${v}_unch"  "data/rendeq_${v}/manifest_unchanged.jsonl"     "data/rendeq_${v}/images"
  a2_set "${v}_fixed" "data/rendeq_${v}_fixed/manifest_changed.jsonl" "data/rendeq_${v}_fixed/images"
  if [ "$v" = "v4" ]; then
    python - "$MKEY" <<'EOF'
import json, sys
m = sys.argv[1]
old = {(json.loads(l)["instance_id"], json.loads(l)["style_idx"]): json.loads(l) for l in open(f"results/v4_{m}_merged/seed0.jsonl")}
new = [json.loads(l) for l in open(f"results/a2_v4_unch_{m}/seed0.jsonl")]
same = sum(old[(r["instance_id"], r["style_idx"])]["parsed_answer"] == r["parsed_answer"] for r in new)
lpd = [abs(old[(r["instance_id"], r["style_idx"])]["mean_token_logprob"] - r["mean_token_logprob"]) for r in new
       if r["mean_token_logprob"] is not None and old[(r["instance_id"], r["style_idx"])]["mean_token_logprob"] is not None]
tok = sum(r.get("token_logprobs") is not None for r in new)
print(f"[A2 check] {m}: answers reproduced {same}/{len(new)}, median |delta mean logprob| {sorted(lpd)[len(lpd)//2]:.2e}, token lists {tok}/{len(new)}")
if tok < 0.99 * len(new):
    sys.exit("[A2 check] FAILED: token log-probs missing")
EOF
  fi
done

# ---- A3: P(True) with the question, every rendering --------------------------------------------------
for v in v4 v5 v6; do
  python compute_ptrue_all.py --predictions "results/${v}_${MKEY}_merged/seed0.jsonl" \
    --manifest "data/rendeq_${v}_merged/manifest.jsonl" --model "$MODEL" --out "results/a3_${v}_${MKEY}.jsonl" \
    2>&1 | tee -a "results/a3_${v}_${MKEY}.log"
done

# ---- A4: strong pixel augmentations ------------------------------------------------------------------
for v in v4 v5 v6; do
  D="results/a4_${v}_${MKEY}"; mkdir -p "$D"
  [ -s "$D/seed0.jsonl" ] || { python rendereq_infer.py --manifest "data/rendeq_${v}_strongaug/manifest.jsonl" \
      --img-dir "data/rendeq_${v}_strongaug/images" --model "$MODEL" --out "$D/seed0.jsonl" --seed 0 --backend hf \
      2>&1 | tee "$D/run.log"; no4bit "$D/run.log"; }
  [ -s "$D/seed0_scored_full.jsonl" ] || python score_predictions.py --predictions "$D/seed0.jsonl" \
      --manifest "data/rendeq_${v}_strongaug/manifest.jsonl" --out "$D/seed0_scored_full.jsonl"
done

# ---- R3: real-data anchor v3 (fixed) -----------------------------------------------------------------
D="results/r3_real_${MKEY}"; mkdir -p "$D"; MAN="data/rendeq_real_anchor_v3/manifest.jsonl"; IMG="data/rendeq_real_anchor_v3/images"
[ -s "$D/seed0.jsonl" ] || { python rendereq_infer.py --manifest "$MAN" --img-dir "$IMG" --model "$MODEL" \
    --out "$D/seed0.jsonl" --seed 0 --backend hf --save-token-logprobs 2>&1 | tee "$D/run_seed0.log"; no4bit "$D/run_seed0.log"; }
[ -s "$D/baselines_seed0.jsonl" ] || python rendereq_baselines.py --predictions "$D/seed0.jsonl" --manifest "$MAN" \
    --img-dir "$IMG" --model "$MODEL" --out "$D/baselines_seed0.jsonl" --backend hf 2>&1 | tee "$D/run_baselines.log"
[ -s "$D/seed0_scored_full.jsonl" ] || python score_predictions.py --predictions "$D/seed0.jsonl" --manifest "$MAN" \
    --baselines "$D/baselines_seed0.jsonl" --out "$D/seed0_scored_full.jsonl"
python compute_ptrue_all.py --predictions "$D/seed0.jsonl" --manifest "$MAN" --img-dir "$IMG" --model "$MODEL" \
    --out "results/a3_real_${MKEY}.jsonl"     # resumable: skips instances already written

# ---- A5: PlotQA's own images -------------------------------------------------------------------------
D="results/a5_orig_${MKEY}"; mkdir -p "$D"
[ -s "$D/seed0.jsonl" ] || { python rendereq_infer.py --manifest data/rendeq_real_original/manifest.jsonl \
    --img-dir data/rendeq_real_original/images --model "$MODEL" --out "$D/seed0.jsonl" --seed 0 --backend hf \
    --save-token-logprobs 2>&1 | tee "$D/run.log"; no4bit "$D/run.log"; }
echo "Audit GPU experiments complete for $MKEY ($MODEL)."
