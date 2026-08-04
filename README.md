# Supplementary Material

This bundle accompanies the anonymous EACL submission "When Does Consensus Mean
Correctness? Measuring the Agreement--Accuracy Coupling with Semantics-Preserving
Re-Rendering." It contains the code used to build the RENDEQ generator and to run
every analysis reported in the paper, plus a small illustrative sample of the
generated data. Per double-blind policy, the full dataset, the complete result
files, and a public repository link are withheld until camera-ready (see the
Ethics Statement in the paper); this bundle is scoped to what a reviewer needs to
inspect the method and reproduce a result on a small scale.

## Contents

```
supplementary/
  code/            generator, inference/scoring harness, and every analysis script
  sample_data/     14 illustrative RENDEQ instances (2 per plot family, 112 renderings)
  README.md        this file
```

## `code/`

- `rendeq_generator.py` — the RENDEQ generator (Section 5 of the paper). Produces
  a render-equivalence set `(D, q, a*, {intermediate reads}, {(theta_i, x_i)})` per
  instance: exact data, an exact programmatic answer, and `K` cosmetically distinct
  renderings that share that answer by construction. No GPU or model dependency.
- `rendereq_infer.py` — the inference harness that queries a VLM on each rendering.
  Structurally excludes the answer key from anything the model sees.
- `rendereq_baselines.py` — the five label-free/weak-label baselines (B1--B5) compared
  against agreement ($\mathrm{REA}$) throughout the paper.
- `rendereq_metrics.py` — $\mathrm{REA}$, $\mathrm{RM}$, RFR, RER, AUROC, risk--coverage,
  ECE, McNemar's test, and the cluster-bootstrap routines used for every confidence
  interval reported in the paper.
- `score_predictions.py` — the only script that loads the answer key; computes accuracy,
  $\mathrm{REA}$, and $\mathrm{RM}$ against ground truth.
- `analyze_*.py`, `ablate_tau.py`, `compute_L.py`, `compute_rea_pair.py`,
  `compute_rfr_rer.py`, `per_family_2way_bootstrap.py`, `rea_b1_combined.py`,
  `style_factor_bootstrap.py` — the scripts behind each numbered table and figure in
  the paper (aggregation vs. self-consistency, error decomposition, calibration, the
  $K$-ablation, the style-factor attribution, the diffuseness estimate $\hat L$, and
  the REA-vs-B1 logistic combination).
- `requirements.txt` — Python dependencies.

Some module docstrings show example CLI invocations against an earlier internal
dataset layout (paths like `/ephemeral/rendeq_data_v2/...`); these are illustrative
only. To run against the sample data in this bundle, point `--manifest` at
`sample_data/manifest_sample.jsonl` and `--img-dir` at `sample_data/images/`.

## `sample_data/`

Two instances from each of the paper's seven plot families (bar, grouped bar,
stacked bar, line, scatter, pie, log-axis), each with its full set of 8 renderings
(`manifest_sample.jsonl` + `images/`) — 14 instances, 112 images total. This is a
small excerpt of one full dataset instantiation (`v4` in the paper's replication);
the same generator, run with different seeds, produces the other two independently
generated instantiations (`v5`, `v6`) pooled throughout the results.

Every instance in `manifest_sample.jsonl` carries:
- `instance_id`, `family`, and `question` (type and text),
- the exact answer `answer` (value, type, and the intermediate reads it was computed
  from),
- `renderings`: the 8 style configurations and their image filenames.

All data is synthetic: category and series labels (e.g. "South", "Q4", "Site D")
are generator-assigned placeholders, not real-world entities.

## Anonymity

This bundle has been checked for author names, institutional affiliations, and
identifying file paths. Any remaining generic paths (e.g. `/ephemeral/...`) refer
to a scratch mount name used during development and do not identify the authors
or their institution.

## License (at camera-ready)

The generator, agreement/aggregation code, and evaluation scripts will be released
under the MIT license; the RENDEQ data (instances, manifests, and rendered images)
under CC-BY-4.0, per the paper's Ethics Statement.
