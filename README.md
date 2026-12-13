# RENDEQ: render-equivalence sets for testing consensus-based hallucination detection

Code for the paper *When Does Consensus Mean Correctness? Testing Consistency-Based Hallucination Detection in VLMs with Re-Rendered Charts*.

RENDEQ redraws the data behind a chart in many styles. Every rendering in a set shares a programmatically exact answer. A VLM is asked the same question on every rendering, and two quantities are computed from its answers:
- **REA**, the agreement across renderings;
- **RM**, the answer aggregated across them (mode or median).

Both are scored against the exact key. The repository contains:
- the generator;
- the inference, baseline and scoring code;
- the SLURM jobs of the final runs (three inputs of `merge_pools.py` come from earlier runs of the same code whose job scripts are not included, see step 2);
- the analysis scripts that turn those outputs into the paper's numbers, with the stored JSON of every script that writes one;
- the figure scripts.

## Layout

| Path | Contents |
|---|---|
| `rendeq_generator.py` | The generator: data → question → exact answer and intermediate reads → K styled renderings (matplotlib and plotly), with self-checks |
| `rendereq_infer.py`, `rendereq_baselines.py`, `score_predictions.py`, `rendereq_metrics.py` | Inference (greedy, at most 64 new tokens), the B2–B5 answers, per-run scoring, metrics. These scripts predate some of the paper's rules: `score_predictions.py`'s summary AUROC table uses the earlier majority-of-renderings target with case-sensitive matching, and `rendereq_baselines.py`'s own P(True) omits the question and its agreement scores use exact strings. Every number in the paper is recomputed from the raw per-rendering rows by `analysis/recompute_merged.py` and the other analysis scripts, which apply the paper's rules (RM-correctness target, case folding, the τ rule for B3–B5); the paper's P(True) is `compute_ptrue_all.py` |
| `build_oos_paired.py`, `compute_token_agg.py` | Out-of-style split on the paper's own instances, and token-level aggregation over the eight views |
| `retry_truncated.py` | Regenerates the answers that hit the 64-token cap with a larger cap (used for EXAONE-4.5-33B, 256 tokens) |
| `ex_token_logprobs.py` | Re-runs EXAONE-4.5-33B's 256-token answers greedily with per-token log-probabilities, checking each against the stored output (job `slurm/run_e2_exaone_tokens.sh`) |
| `compute_ptrue_all.py`, `compute_semantic_entropy.py`, `rea_b1_combined.py` | P(True) with the question shown, semantic entropy, the REA+B1 combination. The `main()` of the last two scores against the earlier majority target, and `compute_semantic_entropy.py`'s own signal divides the entropy by the log of the cluster count. The paper uses its `cluster_answers` with plain negative entropy, as `analysis/recompute_merged.py` computes it |
| `build_real_data_anchor.py`, `prepare_plotqa_original.py` | Real-data check from PlotQA tables, and PlotQA's own images |
| `build_augmentation_baseline.py`, `build_strong_augmentation.py` | Mild and strong pixel-augmentation arms |
| `merge_pools.py`, `rebuild_fixtick.py`, `make_fixtick_sets.py`, `splice_fixtick.py` | Assemble the final pools, and the tick-locator fix (described in the paper's data-validation appendix) |
| `slurm/` | GPU jobs (set `REPO_ROOT`, your account and QoS before `sbatch`) |
| `analysis/` | Scripts that produce every number in the paper, with the stored JSON of every script that writes one (`audit_lhat_qtype.py`, `sim_lhat_finiteK.py` and `audit_library_balance.py` only print) |
| `figures/` | Figure scripts |
| `requirements/` | Exact package lists of the inference, analysis and rendering environments |
| `sample_data/` | 14 instances of v4 (two per family) in their final form, with all 8 renderings each |

The full generated data (`data/`) and the model outputs (`results/`) are not part of this repository. The data will be released under CC-BY-4.0.

## Quick look on the sample data

Each record in `sample_data/manifest_sample.jsonl` holds:
- the question;
- the exact answer with the intermediate reads it was computed from;
- the style of each of the 8 renderings.

All labels are generator-assigned placeholders. To run one model on the sample and score it:

```
python3 rendereq_infer.py --manifest sample_data/manifest_sample.jsonl --img-dir sample_data/images \
    --model Qwen/Qwen2.5-VL-3B-Instruct --out results/sample_3b.jsonl
python3 score_predictions.py --predictions results/sample_3b.jsonl \
    --manifest sample_data/manifest_sample.jsonl --out results/sample_3b_scored.jsonl
```

Fourteen instances only show that the pipeline runs. The scorer's summary statistics and its directional check are not meaningful at this size.

`python3 rendeq_generator.py --render` runs the generator's self-checks and draws a few sets into `./_rendeq_smoke/`.

## Environments and hardware

| Purpose | Key versions | Package list |
|---|---|---|
| Inference: Qwen2.5-VL 3B/7B/32B, InternVL2-8B, all baselines | Python 3.10, torch 2.5.1+cu121, transformers 5.14.1, accelerate 1.14.0, qwen-vl-utils 0.0.14 | `requirements/inference.txt` |
| Inference: Gemma-3-12B and EXAONE-4.5-33B (need torch ≥ 2.6) | as above, torch 2.6.0+cu124 | `requirements/inference_gemma3.txt` |
| Analysis and figures (CPU) | numpy 2.2.6, matplotlib 3.10.9, scipy 1.15.3 | `requirements/analysis.txt` |
| Rendering the chart images | matplotlib 3.10.9 for the original renderings and 3.11.2 for the regenerated ones (both read from the PNG metadata), plotly 5.24.1, kaleido 0.2.1 (kaleido 1.x is incompatible with plotly 5.x) | `requirements/rendering.txt` (the environment of the regenerated renderings, Python 3.14) |

- **GPUs:** A100 80 GB. Qwen2.5-VL-32B runs on one GPU with `--mem=96000MB`. One job, Gemma-3-12B in `run_review_gpu.sh`, ran on an H200 with the same bf16 code.
- **Gated model:** Gemma-3-12B is gated on the Hugging Face Hub. Accept its license, then run `export HF_TOKEN=...` before `sbatch`.
- **Model licenses:** Qwen2.5-VL-7B/32B Apache-2.0, Qwen2.5-VL-3B Qwen Research License, InternVL2-8B MIT, Gemma-3-12B Gemma Terms of Use, EXAONE-4.5-33B EXAONE AI Model License Agreement 1.2-NC (non-commercial).

## Fixed settings

No model is trained or fine-tuned. Every result comes from inference with the released checkpoints, followed by CPU analysis. No hyperparameter search was run.

- **Decoding:** greedy, at most 64 new tokens (256 for EXAONE-4.5-33B), K=8 renderings per instance, bf16.
- **Images:** the Qwen processor keeps each image at native resolution within its default pixel limits. InternVL2-8B receives one bicubic 448×448 resize without its dynamic tiling. Gemma-3-12B uses its own chat template and default image processing.
- **Scoring:** a numeric answer is correct within τ=5% of the key relative to its magnitude (within 1e-6 when the key is zero). A categorical answer is correct on an exact match after trimming and case folding.
- **B3:** eight samples at temperature 0.7 (1.0 in the robustness appendix), other sampling parameters at each model's released defaults (top-k 50, top-p 1.0 for the Qwen models and InternVL2-8B; top-k 64, top-p 0.95 for Gemma-3-12B). The main B3 samples were drawn without an explicit sampling seed, so a rerun reproduces them only in distribution.
- **Repetition penalty:** the Qwen models' released generation configuration sets a repetition penalty of 1.05. It applies to all their generations, greedy ones included, and to the token scores that B1 averages.
- **B6 (P(True)):** shows the question and the parsed rendering-0 answer (the first 80 characters of the output when it does not parse) and reads the softmax mass on "Yes", renormalized over "Yes" and "No" (`compute_ptrue_all.py`).
- **Compute:** about 128 A100-hours plus 2 H200-hours over all our cluster jobs, including review-period and failed runs, as the paper's implementation appendix reports.
- **Model revisions:** every run used one Hugging Face Hub commit per model, the only snapshot in our model cache. Our scripts load each model's default branch. To load exactly these weights after a model repository changes, pass `revision=<commit>` to `from_pretrained`, or fetch them with `huggingface-cli download <model> --revision <commit>`.

  | Model | Commit |
  |---|---|
  | `Qwen/Qwen2.5-VL-3B-Instruct` | `66285546d2b821cf421d4f5eb2576359d3770cd3` |
  | `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
  | `Qwen/Qwen2.5-VL-32B-Instruct` | `7cfb30d71a1f4f49a57592323337a4a4727301da` |
  | `OpenGVLab/InternVL2-8B` | `6fb9ad6924f69424e57fab2ab061d707688f0296` |
  | `google/gemma-3-12b-it` | `96b6f1eccf38110c56df3a15bffe176da04bfd80` |
  | `LGAI-EXAONE/EXAONE-4.5-33B` | `570aa4b15a4f45ba1133072b45f50198f6e3b4fd` |

## Reproducing the paper

All commands run from the repository root.

**1. Data.**

| Data | Built by | Seed |
|---|---|---|
| Synthetic instantiations v4, v5, v6 (350 instances each, K=8, 50 per family) | `python3 rendeq_generator.py --build data/rendeq_v4 --n-per-family 50 --K 8 --seed 0`, then the same with `--answerability-fixes` into `data/rendeq_v4_fixed` (v5 and v6 likewise). `merge_pools.py` keeps the fixed version of every instance the fixes changed. | 0, 1, 2 |
| Real-data tables (350 PlotQA validation tables) | `build_real_data_anchor.py --annotations <annotations_val.json> --out data/rendeq_real_anchor_v3` | 100 |
| PlotQA's own images (285 instances) | `prepare_plotqa_original.py` | — |
| Mild pixel arm | `build_augmentation_baseline.py` | 200 |
| Strong pixel arm | `build_strong_augmentation.py` | 300 |
| Out-of-style split (dark theme held out, and dark theme only) | `build_oos_paired.py --v v4` (v5, v6 likewise) | replays 0, 1, 2 |

**2. GPU jobs** (one per model where a model key is taken). Each script's header lists its outputs.

| Result | Job |
|---|---|
| Main inference and baselines B1–B6 in bf16 for 3B, 7B, InternVL2-8B | `slurm/run_rerun_bf16.sh` |
| Gemma-3-12B | `slurm/run_fourth_model.sh`, `slurm/run_pixel_m4.sh` |
| Qwen2.5-VL-32B | `slurm/run_32b.sh`, `slurm/run_pixel_q32.sh` |
| Token log-probabilities, P(True) with the question, strong pixel arm, real data, PlotQA images | `slurm/run_audit_gpu.sh <3b\|7b\|internvl\|m4\|q32>` |
| Re-run of the renderings affected by the tick-locator fix | `slurm/run_fixtick.sh <model>` |
| B3 samples at temperature 1.0, P(True) for the aggregated answer, standard verbalized confidence | `slurm/run_review_gpu.sh <model>` (runs `compute_review_signals.py`) |
| Out-of-style split and token-level aggregation | `slurm/run_m2m3.sh <model>` |
| EXAONE-4.5-33B: main, pixel arm, P(True), then the 256-token re-run of cut-off answers (model key `ex256`) | `slurm/run_exaone.sh main`, `pixel`, `ptrue`, `retry` |

Order: run the main-inference jobs (the first three rows), then `merge_pools.py` below, because the other jobs read the merged pools and manifests it writes; `splice_fixtick.py` runs after `run_fixtick.sh`. `merge_pools.py` also reads three inputs from earlier runs of the same `rendereq_infer.py` and `rendereq_baselines.py` code whose job scripts are not included: the unchanged 3B instances (`results/{v}_3b/`), the bf16 baselines of 7B and InternVL2-8B on unchanged instances (`results/{v}_{m}/baselines_seed0.jsonl`), and 3B's mild pixel arm on v4 (`results/v4_augcontrol_3b/`). The paths are listed in its docstring.

Assemble the final pools on CPU:

```
python3 merge_pools.py --models 3b 7b internvl m4 q32
python3 splice_fixtick.py 3b 7b internvl m4 q32
```

**3. Analysis.** Set `MODELS="7b 3b internvl m4 q32"`. The resample counts below reproduce the stored JSONs in `analysis/`.

| Paper content | Command |
|---|---|
| Tables 2–3, Fig. 2, per-model and per-family results, calibration, K and τ, pitfall, mild pixel arm, held-fixed ablation, lifts | `NB=5000 python3 analysis/recompute_merged.py` (its B6 column and Holm list use an earlier P(True) without the question; the paper's B6 row and Holm correction come from `b6q_tables.py` below) |
| Diffuseness and render-flip rate by family | `python3 analysis/recompute_extras.py` |
| Robustness checks | `NB=1000 python3 analysis/adversarial_audit.py`, `NB=1000 python3 analysis/audit_splithalf.py` |
| Residual key problems, L̂ at K=4/6/8, effect of the tick-locator bug | `python3 analysis/audit_keys.py`, `python3 analysis/audit_lhat_k.py`, `MODELS="7b 3b internvl m4" python3 analysis/audit_mislabel.py` (reads the pre-fix `*_pretick` pools) |
| Token-log-probability and P(True) variants, strong pixel arm, real data, PlotQA images | `NB=2000 python3 analysis/analyze_audit_gpu.py` |
| P(True) with the question (B6) and the Holm correction | `python3 analysis/b6q_tables.py` |
| Families without value labels; ties and clustering of concentrated errors; concentrated errors by question type; the axis-from-zero quirk | `NB=2000 python3 analysis/review_nolabel.py`, `NB=10 python3 analysis/review_concentrated.py`, `MODELS="7b 3b internvl m4 q32" NB=10 python3 analysis/audit_lhat_qtype.py`, `NB=10 python3 analysis/audit_axiszero.py` |
| Concentrated versus diffuse errors within extremum questions, the REA+B1 combination on unseen renderings, RM without the value-label families; REA vs B1 within question type; the pixel arm without the value-label families; agreement with other models as a second signal | `MODELS="7b 3b internvl m4 q32" NB=10 python3 analysis/audit_second_pass.py`, the same for `analysis/audit_qtype_strata.py`, `analysis/audit_pixel_nolabel.py` and `analysis/audit_crossmodel.py` (each uses `NBOOT=2000` resamples by default) |
| Pixel-arm mode versus self-consistency accuracy (App. H) | `NB=2000 python3 analysis/audit_pixel_vs_sc.py` |
| Final internal review: B3 against a label neither signal shares (App. M), compute-matched leave-one-out comparators (App. K), the REA+B1 combination bootstrap with the 5-fold estimator (App. G), Holm over the held-fixed tests (App. M), accuracy by aspect ratio (App. D) | `NB=2000 PARTS="E1 E3 E5 X" python3 analysis/audit_open_items.py`, and the slow E4 part as one process per model, `PARTS=E4 MODELS=<m> NB=2000 OUT_JSON=analysis/audit_open_items_E4_<m>.json python3 analysis/audit_open_items.py`, merged into the `E4` key of `analysis/audit_open_items.json` |
| Line questions that admit another reading (App. D), labels against library lifts on bar and log-axis charts (App. G), the rank-combination leave-one-out comparator (App. K), results without the ambiguous line questions (App. D), the finite-K simulation (App. M), library balance by instantiation (Table 7) | `python3 analysis/audit_line_ambiguity.py` (writes the JSON the next script reads), then `MODELS="7b 3b internvl m4 q32" NB=2000 python3 analysis/audit_final_checks.py`; `python3 analysis/sim_lhat_finiteK.py`; `python3 analysis/audit_library_balance.py` |
| Labels against library on their common instances (paired) | `NB=5000 python3 analysis/paired_factor_test.py` (`DRAWS=20 NB=2000` for the sensitivity check) |
| B3 and semantic entropy scored against their own self-consistency answer | `NB=5000 python3 analysis/rescore_sc_target.py` |
| B3 and semantic entropy at temperature 1.0, P(True) for the aggregated answer, standard verbalized confidence | `NB=5000 python3 analysis/analyze_review_gpu.py` |
| Human answerability audit | `analysis/A1_detail.json`, `analysis/score_A1.json` (scored by `analysis/score_A1.py`) |
| Out-of-style split and token-level aggregation (App. N) | `NB=5000 python3 analysis/analyze_m2_oos.py`, `NB=5000 python3 analysis/analyze_m3_tokagg.py` |
| EXAONE-4.5-33B (App. O) | `MODELS="ex256 ex" NB=5000 python3 analysis/analyze_m4_exaone.py`, `MODELS="ex256" NB=5000 python3 analysis/analyze_m4_robust.py`, `MODELS="ex256" NB=5000 OUT_JSON=analysis/m4_splithalf.json python3 analysis/audit_splithalf.py`, `MODELS="ex256" NB=5000 OUTNAME=recompute_merged_ex256.json python3 analysis/recompute_merged.py` for every other section, and `MODELS="ex256" NB=5000 python3 analysis/analyze_e2_exaone.py` for token log-probability over the answer tokens alone |
| Second blind reading of every concentrated error (App. M) | `analysis/M4_detail.json` (items, answers, outcome per item), `analysis/score_M4.json` (scored by `analysis/score_M4.py`). The analysis plan and decision rule, fixed before any answer, are in `analysis/M4_PLAN.md`. The page was built by `analysis/build_M4_kit.py` from `analysis/M4_page_template.html` |

**4. Figures.**

```
python3 figures/make_figures.py
python3 figures/make_fig_coupling.py
```

**Statistics:**
- Intervals are cluster bootstraps over instances.
- Cross-model summaries average per-model differences.
- Families use a two-way bootstrap.
- The detector comparisons use a Holm correction over 35 tests.
- Bootstrap and cross-validation use seed 42, except the held-fixed ablations, the per-factor lifts and several appendix checks, which use seed 0 (as the paper states).
- The REA+B1 combination has an L2 penalty of 1e-3 and 5 folds. Its intervals in the paper refit the same 5-fold combination in each of 2000 bootstrap replicates (`analysis/audit_open_items.py`, part E4). The faster 3-fold, 300-replicate refit in `rea_b1_combined.py` and `recompute_merged.py` section C is superseded.

## License

The code is released under the MIT license (see `LICENSE`), and the data under CC-BY-4.0.
