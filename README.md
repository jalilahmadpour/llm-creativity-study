# Characterizing LLM Scientific Concept Generation: A Multi-Dimensional Measurement Study

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20618235-blue.svg)](https://doi.org/10.5281/zenodo.20618235)

## Overview

This repository contains the complete data, analysis pipeline, and results for a multi-dimensional characterization of **9,666 LLM-generated scientific concept descriptions** from seven state-of-the-art models across five scientific domains.

Rather than making claims about creativity or novelty, this work measures **39 metrics across 5 dimensions** — coherence, domain relevance, lexical profile, structural properties, and semantic position — providing calibrated measurements and validated methodology for future research.

> **Revision note (June 2026):** This is the revised version (PONE-D-26-16916). It expands the original five-model study to seven models (adding the frontier reasoning model GPT-5.5 and the open-weight Gemma-3-27B), growing the corpus from 6,703 to 9,666 analyzed outputs, and adds post-hoc pairwise tests, centroid bootstrap stability, a shuffled-domain baseline, a threshold-sensitivity sweep, a within-model temperature analysis, and a manual grammar audit. See `RUNBOOK_revision_experiments.md` and the "Revision additions" section below.

## Key Findings

1. **Structural variation dominates semantic variation** between models (epsilon-squared = 0.35–0.54 vs. ~0.01–0.14), with all pairwise model differences significant on the top structural metrics (Dunn's test, Bonferroni-corrected: 21/21 pairs for paragraph count)
2. **Prompt framing** systematically shifts output characteristics; discovery framing produces more academic text closer to known concepts
3. **Temperature effects** are monotonic and powerful (perplexity rises with temperature) and **replicate across two independent full-range models** (GPT-4.1 and the open-weight Gemma-3-27B)
4. **Cross-model embedding consistency** is moderate (Spearman rho = 0.38–0.67) and is **not explained by embedding dimensionality**, cautioning against single-model semantic claims
5. **Semantic positions are robust** to calibration sampling (bootstrap cosine similarity >= 0.99) and exceed a shuffled-domain baseline in 96.8–98.7% of cases

## Experimental Design

| Model | Type | Vendor | Temperature | Records |
|-------|------|--------|-------------|---------|
| GPT-4.1 | Standard | OpenAI | 0.7, 1.0, 1.3 | 2,219 |
| Claude Sonnet 4.5 | Standard | Anthropic | 0.7, 1.0 | 1,498 |
| Claude Opus 4.5 | Standard | Anthropic | 0.7, 1.0 | 1,487 |
| GPT-5.2 | Reasoning | OpenAI | Default | 750 |
| o4-mini | Reasoning | OpenAI | Default | 749 |
| GPT-5.5 | Reasoning | OpenAI | Default | 713 |
| Gemma-3-27B (QAT) | Open-weight | Google | 0.7, 1.0, 1.3 | 2,250 |

Record counts are after coherence and domain-relevance filtering (total analyzed: 9,666).

**Domains:** Physics, Biology, Mathematics, Philosophy, Economics

**Prompt Types:** Direct Invention, Discovery Framing, Theoretical Framework

**Calibration:** 31 concepts per domain (20 control + 6 known + 5 novel = 155 total)

**Embedding Models:** all-mpnet-base-v2 (2020), bge-large-en-v1.5 (2023), nomic-embed-text-v1.5 (2024), gte-large-en-v1.5 (2024)

## Repository Structure

```
├── README.md
├── LICENSE
├── CITATION.cff
├── RUNBOOK_revision_experiments.md           # how the two new models + Stages 9-12 were run
├── Characterizing_..._FINAL.docx             # revised manuscript (Word)
│
├── data/
│   ├── raw_generations.jsonl                 # raw LLM outputs (Git LFS)
│   ├── calibration_concepts_expanded.json    # 155 calibration concepts
│   └── processed/                            # intermediate stage outputs (regenerated)
│
├── results/
│   ├── final_report.json                     # aggregated statistics (N = 9,666)
│   ├── cross_comparisons.json                # Kruskal-Wallis H tests
│   ├── posthoc_by_model.json                 # Dunn's post-hoc (by model, 21 pairs)
│   ├── posthoc_by_prompt_type.json           # Dunn's post-hoc (by prompt)
│   ├── posthoc_by_temperature.json           # Dunn's post-hoc (by temperature)
│   ├── domain_report.json                     # domain relevance filtering report
│   ├── robustness_report.json                # NEW: bootstrap centroid stability + shuffled baseline
│   ├── threshold_sensitivity.json            # NEW: coherence-threshold sweep (0.10-0.30)
│   ├── temperature_correlations.json         # NEW: within-GPT-4.1 temperature Spearman rho
│   └── dimension_consistency.json            # NEW: embedding agreement by dimensionality/year
│
├── embeddings/
│   └── semantic_report.json                  # cross-model consistency report
│
├── scripts/
│   ├── 00_generate_gpt55.py / 00_generate_gpt55_batch.py   # generate GPT-5.5
│   ├── 00_generate_opensource.py             # generate Gemma-3-27B (local)
│   ├── 00b_merge_and_qc.py                   # merge new generations + QC
│   ├── 01_load_and_validate.py ... 08_posthoc_tests.py     # core pipeline (Stages 1-8)
│   ├── 09_centroid_robustness.py             # NEW: bootstrap + shuffled baseline
│   ├── 10_threshold_sensitivity.py           # NEW: threshold sweep
│   ├── 11_temperature_correlation.py         # NEW: within-model temperature
│   ├── 12_dimension_consistency.py           # NEW: embedding dim/year grouping
│   ├── run_analysis_pipeline.sh              # master runner
│   └── requirements.txt
│
├── prompts/
│   ├── prompt_templates.md                   # full prompt texts
│   └── prompts.json                          # the 15 prompts (machine-readable)
│
└── paper/
    ├── manuscript.pdf / manuscript.tex       # revised manuscript (PLOS LaTeX -> PDF)
    ├── supporting_information.pdf / .tex      # revised SI
    ├── manuscript.docx / supporting_information.docx
    └── figures/                              # Fig1-Fig6 (PNG)
```

## Quick Start: Reproducing the Analysis

### Prerequisites
- Python 3.10+
- NVIDIA GPU recommended for Stage 6 (embeddings) and for local Gemma generation
- ~16 GB RAM, ~8 GB disk for models

### Setup
```bash
git clone https://github.com/jalilahmadpour/llm-creativity-study.git
cd llm-creativity-study
git lfs pull                       # fetch the raw_generations.jsonl data
pip install -r scripts/requirements.txt
python -c "import nltk; nltk.download('words'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng')"
```

### Run full pipeline (Stages 1-12)
```bash
cd data
bash ../scripts/run_analysis_pipeline.sh ../scripts auto
```
Generation of the two added models (Stages 00 / 00b) requires API access (GPT-5.5) and a local GPU (Gemma); see `RUNBOOK_revision_experiments.md`.

## Metrics Summary (39 total)

| Dimension | Count | Metrics |
|-----------|-------|---------|
| D1: Coherence | 2 | Perplexity, semantic consistency |
| D2: Domain Relevance | 2 | Keyword density, core keyword hits |
| D3: Lexical Profile | 6 | TTR, OOV rate, vocab overlap, technical density, hapax ratio, avg syllables |
| D4: Structural | 6 | Avg sentence length, sentence count, paragraph count, FK grade, FK ease, definition density |
| D5: Semantic Position | 23 | Per-model (x4): centroid dist (cos + euc), nearest dist, avg dist, percentile; + per-model 2-sigma flag; cross-model: mean, std, range |

The 39 continuous metrics comprise 20 per-model D5 continuous metrics + 3 cross-model + 16 (D1-D4). The four per-model binary in-distribution (2-sigma) flags are reported descriptively. Effect-size tables cover 35 metrics (the two domain-relevance filter metrics, average syllables, and vocabulary overlap are reported descriptively).

## Revision additions (June 2026)

- **Two new models:** GPT-5.5 (frontier reasoning) and open-weight Gemma-3-27B-Instruct-QAT (run locally), under the identical protocol.
- **Post-hoc pairwise tests** (Dunn, Bonferroni) across all 21 model pairs.
- **Centroid bootstrap stability** (1,000 resamples) and a **shuffled-domain (label-permutation) baseline**.
- **Threshold-sensitivity sweep** of the coherence filter (0.10-0.30).
- **Within-model temperature analysis** (GPT-4.1) plus Gemma replication across the full temperature range.
- **Manual grammar audit** of 200 stratified outputs (95.5% error-free), replacing the unusable automated grammar metric.

## Data & Code Availability

Archived on Zenodo: **[10.5281/zenodo.20618235](https://doi.org/10.5281/zenodo.20618235)** (concept DOI; resolves to the latest release). The pipeline is fully reproducible from `data/raw_generations.jsonl`.

## Citation

```bibtex
@article{ahmadpour2026characterizing,
  title   = {Characterizing {LLM} Scientific Concept Generation: A Multi-Dimensional Measurement Study},
  author  = {Ahmadpour, Jalil},
  year    = {2026},
  note    = {Data and code: Zenodo, doi:10.5281/zenodo.20618235},
  url     = {https://github.com/jalilahmadpour/llm-creativity-study}
}
```

## License

MIT License — see [LICENSE](LICENSE). Generated text data is provided for research purposes; outputs were produced by commercial LLM APIs (OpenAI, Anthropic) and a local open-weight model (Google Gemma), subject to the respective providers' terms.
