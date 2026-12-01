#!/bin/bash
#SBATCH -J rendereq_fixtick
#SBATCH -o fixtick_%j.out
#SBATCH -e fixtick_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64000MB
#SBATCH -A <account>
#SBATCH -q <qos>
#SBATCH -t 1-00:00:00
#
# Tick-locator fix (2026-11-29, found by the A1 human audit). 813 of 8400 main renderings and 237 of 2800
# real-anchor renderings (horizontal matplotlib bar-type charts with sparse/dense ticks) lost or misplaced
# their category labels. Their images are now fixed in place. This job re-runs, in bf16, only what used them:
#   fx_{v}_{unch|fixed}_{m}/seed0.jsonl      main inference on the affected renderings (with token log-probs)
#   fx_{v}_{unch|fixed}_{m}/baselines_r0.jsonl  B1-B6 for instances whose rendering 0 was affected
#   fx_a3_{v}_{m}.jsonl                      P(True) with the question, instances with any affected rendering
#   fx_aug_{v}_{unch|fixed}_{m}/seed0.jsonl  mild pixel arm, instances whose rendering 0 was affected
#   fx_saug_{v}_{m}/seed0.jsonl              strong pixel arm, same instances
#   fx_real_{m}/...                          the same for the real-data anchor v3
# Inputs come from make_fixtick_sets.py (data/fixtick/). Afterwards (CPU, local): python3 splice_fixtick.py <m>
# Usage (from slurm/): sbatch run_fixtick.sh 3b|7b|internvl|m4|q32   (m4 is gated: export HF_TOKEN first)
set -euo pipefail
cd "${REPO_ROOT:?export REPO_ROOT=/path/to/this/repository before sbatch}"
module load cuda12.1/toolkit/12.1.1
export HF_HOME="$HOME/hf_cache"; export HF_MODULES_CACHE="$HF_HOME/modules"; export TRANSFORMERS_CACHE="$HF_HOME/hub"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
MKEY="${1:?usage: sbatch run_fixtick.sh 3b|7b|internvl|m4|q32}"
case "$MKEY" in
  3b)       MODEL="Qwen/Qwen2.5-VL-3B-Instruct";  conda activate rendereq ;;
  7b)       MODEL="Qwen/Qwen2.5-VL-7B-Instruct";  conda activate rendereq ;;
  internvl) MODEL="OpenGVLab/InternVL2-8B";       conda activate rendereq ;;
  m4)       MODEL="${FOURTH_MODEL:-google/gemma-3-12b-it}"; conda activate "${M4_ENV:-rendereq_m4}" ;;
  q32)      MODEL="${BIG_MODEL:-Qwen/Qwen2.5-VL-32B-Instruct}"; conda activate rendereq ;;
  *) echo "unknown model key $MKEY"; exit 2 ;;
esac
[ -s data/fixtick/summary.json ] || { echo "FATAL: run make_fixtick_sets.py locally first"; exit 2; }
python -c "import torch, transformers; print('[env]', torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())"
no4bit () { if grep -q "\[4-bit\]" "$1"; then echo "FATAL: $1 shows 4-bit loading"; exit 3; fi; }
infer () {   # $1 manifest  $2 image dir  $3 out dir  [$4 extra flag]
  mkdir -p "$3"
  [ -s "$3/seed0.jsonl" ] || { [ -s "$1" ] || { echo "[skip-empty] $1"; return 0; }
    python rendereq_infer.py --manifest "$1" --img-dir "$2" --model "$MODEL" --out "$3/seed0.jsonl" --seed 0 --backend hf ${4:-} \
      2>&1 | tee "$3/run.log"; no4bit "$3/run.log"; }
}
splice_preds () {   # $1 old full preds  $2 new affected preds  $3 manifest of wanted instances  $4 out
  python - "$1" "$2" "$3" "$4" <<'EOF'
import json, sys
old, new, man, out = sys.argv[1:5]
want = {json.loads(l)["instance_id"] for l in open(man)}
rows = {}
for p in (old, new):
    for l in open(p):
        r = json.loads(l)
        if r["instance_id"] in want:
            rows[(r["instance_id"], r["style_idx"])] = r
with open(out, "w") as fh:
    for k in sorted(rows):
        fh.write(json.dumps(rows[k]) + "\n")
print(f"[splice] {len(rows)} rows for {len(want)} instances -> {out}")
EOF
}

for v in v4 v5 v6; do
  for key in unch fixed; do
    IMG="data/rendeq_${v}/images"; [ "$key" = "fixed" ] && IMG="data/rendeq_${v}_fixed/images"
    D="results/fx_${v}_${key}_${MKEY}"
    infer "data/fixtick/${v}_${key}_rend.jsonl" "$IMG" "$D" --save-token-logprobs
    if [ -s "data/fixtick/${v}_${key}_r0.jsonl" ] && [ ! -s "$D/baselines_r0.jsonl" ]; then
      OLD="results/${v}_${MKEY}_merged/seed0.jsonl"; [ -s "$OLD" ] || OLD="results/r2_${v}_${key}_${MKEY}/seed0.jsonl"
      splice_preds "$OLD" "$D/seed0.jsonl" "data/fixtick/${v}_${key}_r0.jsonl" "$D/spliced_r0.jsonl"
      python rendereq_baselines.py --predictions "$D/spliced_r0.jsonl" --manifest "data/fixtick/${v}_${key}_r0.jsonl" \
        --img-dir "$IMG" --model "$MODEL" --out "$D/baselines_r0.jsonl" --backend hf 2>&1 | tee "$D/run_baselines.log"
    fi
    AIMG="data/rendeq_${v}_augcontrol/images"; [ "$key" = "fixed" ] && AIMG="data/rendeq_${v}_fixed_augcontrol/images"
    infer "data/fixtick/aug_${v}_${key}_r0.jsonl" "$AIMG" "results/fx_aug_${v}_${key}_${MKEY}"
  done
  # P(True) with the question for every instance with an affected rendering (main pool, spliced answers)
  if [ ! -s "results/fx_a3_${v}_${MKEY}.jsonl" ]; then
    OLD="results/${v}_${MKEY}_merged/seed0.jsonl"
    if [ -s "$OLD" ]; then
      cat "data/fixtick/${v}_unch_rend.jsonl" "data/fixtick/${v}_fixed_rend.jsonl" > "results/fx_${v}_${MKEY}_want.jsonl"
      cat "results/fx_${v}_unch_${MKEY}/seed0.jsonl" "results/fx_${v}_fixed_${MKEY}/seed0.jsonl" > "results/fx_${v}_${MKEY}_new.jsonl"
      splice_preds "$OLD" "results/fx_${v}_${MKEY}_new.jsonl" "results/fx_${v}_${MKEY}_want.jsonl" "results/fx_${v}_${MKEY}_spliced.jsonl"
      python compute_ptrue_all.py --predictions "results/fx_${v}_${MKEY}_spliced.jsonl" --manifest "data/rendeq_${v}_merged/manifest.jsonl" \
        --model "$MODEL" --out "results/fx_a3_${v}_${MKEY}.jsonl"
    fi
  fi
  infer "data/fixtick/saug_${v}_r0.jsonl" "data/rendeq_${v}_strongaug/images" "results/fx_saug_${v}_${MKEY}"
done

# real-data anchor v3
D="results/fx_real_${MKEY}"; RIMG="data/rendeq_real_anchor_v3/images"
infer data/fixtick/real_rend.jsonl "$RIMG" "$D" --save-token-logprobs
if [ -s "results/r3_real_${MKEY}/seed0.jsonl" ]; then
  if [ ! -s "$D/baselines_r0.jsonl" ]; then
    splice_preds "results/r3_real_${MKEY}/seed0.jsonl" "$D/seed0.jsonl" data/fixtick/real_r0.jsonl "$D/spliced_r0.jsonl"
    python rendereq_baselines.py --predictions "$D/spliced_r0.jsonl" --manifest data/fixtick/real_r0.jsonl --img-dir "$RIMG" \
      --model "$MODEL" --out "$D/baselines_r0.jsonl" --backend hf 2>&1 | tee "$D/run_baselines.log"
  fi
  if [ ! -s "$D/a3.jsonl" ]; then
    splice_preds "results/r3_real_${MKEY}/seed0.jsonl" "$D/seed0.jsonl" data/fixtick/real_rend.jsonl "$D/spliced_all.jsonl"
    python compute_ptrue_all.py --predictions "$D/spliced_all.jsonl" --manifest data/rendeq_real_anchor_v3/manifest.jsonl \
      --img-dir "$RIMG" --model "$MODEL" --out "$D/a3.jsonl"
  fi
fi
echo "Tick-fix re-run complete for $MKEY. Next (CPU, local): python3 splice_fixtick.py $MKEY"
