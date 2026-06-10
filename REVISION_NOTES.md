# Revision Notes — v2.0 (PONE-D-26-16916, June 2026)

## What changed from the original (v1.0, five models, 6,703 analyzed)

- **Two models added** under the identical protocol: GPT-5.5 (frontier reasoning, OpenAI) and Gemma-3-27B-Instruct-QAT (open-weight, Google, run locally). Corpus: 6,703 -> 9,666 analyzed outputs (9,770 raw). The original five models reproduced their published counts exactly.
- **Post-hoc pairwise tests** (Dunn, Bonferroni) across all 21 model pairs (`results/posthoc_by_model.json`).
- **Centroid bootstrap stability** + **shuffled-domain baseline** (`results/robustness_report.json`, `scripts/09_centroid_robustness.py`).
- **Threshold-sensitivity sweep** of the coherence filter, 0.10-0.30 (`results/threshold_sensitivity.json`, `scripts/10_threshold_sensitivity.py`).
- **Within-model temperature analysis** (GPT-4.1) + Gemma full-range replication (`results/temperature_correlations.json`, `scripts/11_temperature_correlation.py`).
- **Embedding agreement by dimensionality / release year** (`results/dimension_consistency.json`, `scripts/12_dimension_consistency.py`).
- **Manual grammar audit** of 200 stratified outputs (95.5% error-free) replacing the unusable automated grammar metric (reported in the manuscript / SI).
- **Manuscript & SI** rebuilt (PLOS LaTeX -> PDF) under `paper/`; figures renumbered Fig1-Fig6 to match the narrative.
- Three references added/updated; data archived to Zenodo (DOI 10.5281/zenodo.20618235).

Framing is unchanged: this is a **characterization** study, not a novelty/creativity claim.

## Reproducing
`data/raw_generations.jsonl` -> Stages 1-12 (`scripts/run_analysis_pipeline.sh`). Generating the two added models (Stages 00 / 00b) needs API access (GPT-5.5) and a local GPU (Gemma); see `RUNBOOK_revision_experiments.md`.
