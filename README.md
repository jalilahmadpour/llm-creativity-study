# Characterizing LLM Scientific Concept Generation: A Multi-Dimensional Measurement Study

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

This repository contains the complete data, analysis pipeline, and results for a multi-dimensional characterization of **6,703 LLM-generated scientific concept descriptions** from five state-of-the-art models across five scientific domains.

Rather than making claims about creativity or novelty, this work measures **39 metrics across 5 dimensions** — coherence, domain relevance, lexical profile, structural properties, and semantic position — providing calibrated measurements and validated methodology for future research.

## Key Findings

1. **Structural variation dominates semantic variation** between models (ε² = 0.32–0.49 vs. 0.02–0.09), with all pairwise model differences significant (Dunn's test, Bonferroni-corrected)
2. **Prompt framing** systematically shifts output characteristics; discovery framing produces more academic text closer to known concepts
3. **Temperature effects** are monotonic and powerful: perplexity doubles from t=0.7 to t=1.3
4. **Cross-model embedding consistency** is moderate (Spearman ρ = 0.39–0.67), cautioning against single-model semantic claims

## Experimental Design

| Model | Type | Vendor | Temperature | Records |
|-------|------|--------|-------------|---------|
| GPT-4.1 | Standard | OpenAI | 0.7, 1.0, 1.3 | 2,219 |
| Claude Sonnet 4.5 | Standard | Anthropic | 0.7, 1.0 | 1,498 |
| Claude Opus 4.5 | Standard | Anthropic | 0.7, 1.0 | 1,487 |
| GPT-5.2 | Reasoning | OpenAI | Default | 750 |
| o4-mini | Reasoning | OpenAI | Default | 749 |

**Domains:** Physics, Biology, Mathematics, Philosophy, Economics

**Prompt Types:** Direct Invention, Discovery Framing, Theoretical Framework

**Calibration:** 31 concepts per domain (20 control + 6 known + 5 novel = 155 total)

**Embedding Models:** all-mpnet-base-v2 (2020), bge-large-en-v1.5 (2023), nomic-embed-text-v1.5 (2024), gte-large-en-v1.5 (2024)

## Repository Structure

```
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── .gitattributes
│
├── data/
│   ├── raw_generations.jsonl                # 6,770 raw LLM outputs
│   ├── calibration_concepts_expanded.json   # 155 calibration concepts (300-500 tokens each)
│   └── processed/
│       ├── with_coherence.jsonl             # + coherence metrics
│       ├── coherent_filtered.jsonl          # after coherence filter (6,710)
│       ├── with_domain.jsonl                # + domain relevance
│       ├── domain_filtered.jsonl            # after domain filter (6,703)
│       ├── with_lexical_structural.jsonl    # + lexical & structural metrics
│       └── with_semantic.jsonl              # final enriched dataset (39 metrics per record)
│
├── results/
│   ├── final_report.json                    # Aggregated statistics (overall + grouped)
│   ├── cross_comparisons.json               # Kruskal-Wallis H tests
│   ├── posthoc_by_model.json                # Dunn's post-hoc pairwise (by model)
│   ├── posthoc_by_prompt_type.json          # Dunn's post-hoc pairwise (by prompt)
│   ├── posthoc_by_temperature.json          # Dunn's post-hoc pairwise (by temperature)
│   └── domain_report.json                   # Domain relevance filtering report
│
├── embeddings/
│   └── semantic_report.json                 # Cross-model consistency report
│   # Note: .npy embedding files are excluded (too large). Re-generate with Stage 6.
│
├── scripts/
│   ├── 01_load_and_validate.py              # Data loading & schema validation
│   ├── 02_compute_coherence.py              # Perplexity, grammar, semantic consistency
│   ├── 03_filter_coherent.py                # Apply coherence thresholds
│   ├── 04_domain_relevance.py               # Keyword density + zero-shot classification
│   ├── 05_lexical_structural.py             # TTR, OOV, FK grade, etc. (11 metrics)
│   ├── 06_semantic_position.py              # 4 embedding models, centroid distances
│   ├── 07_aggregate_report.py               # Statistical summaries & grouped comparisons
│   ├── 08_posthoc_tests.py                  # Dunn's post-hoc with Bonferroni correction
│   ├── run_analysis_pipeline.sh             # Master runner (Stages 4-8)
│   └── requirements.txt
│
├── prompts/
│   └── prompt_templates.md                  # Full prompt texts used for generation
│
└── paper/
    └── figures/                             # Publication figures (PNG, 300 DPI)
```

## Quick Start: Reproducing the Analysis

### Prerequisites

- Python 3.10+
- NVIDIA GPU recommended for Stage 6 (embedding computation)
- ~16 GB RAM, ~8 GB disk for models

### Setup

```bash
git clone https://github.com/jalilahmadpour/llm-creativity-study.git
cd llm-creativity-study

pip install -r scripts/requirements.txt

python -c "
import nltk
nltk.download('words')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')
"
```

### Run Full Pipeline

```bash
# From the repository root:
cd data
bash ../scripts/run_analysis_pipeline.sh ../scripts auto
```

Or run stages individually — see `scripts/run_analysis_pipeline.sh` for the full command sequence.

### Expected Runtime

| Stage | Description | GPU | CPU |
|-------|-------------|-----|-----|
| 1 | Validation | <1 min | <1 min |
| 2 | Coherence | ~10 min | ~30 min |
| 3 | Coherence filter | <1 min | <1 min |
| 4 | Domain relevance | ~15 min | ~30 min |
| 5 | Lexical & structural | ~3 min | ~5 min |
| 6 | Semantic position | ~45 min | ~6 hours |
| 7 | Aggregation | <1 min | <1 min |
| 8 | Post-hoc tests | <1 min | <1 min |

## Data Format

Each record in `data/processed/with_semantic.jsonl` contains all 39 metrics:

```json
{
  "generation_id": "gpt-4.1_physics_direct_invention_t0.7_001",
  "llm_model": "gpt-4.1",
  "domain": "physics",
  "prompt_type": "direct_invention",
  "temperature": 0.7,
  "raw_text": "...",
  "coherence": {
    "perplexity": 35.2,
    "semantic_consistency": 0.28
  },
  "domain_analysis": {
    "domain_keyword_density": 1.8,
    "domain_core_hits": 5
  },
  "lexical_profile": {
    "type_token_ratio": 0.52,
    "oov_rate": 0.21,
    "vocabulary_overlap": 0.23,
    "technical_term_density": 0.34,
    "hapax_legomena_ratio": 0.70,
    "avg_syllables": 2.1
  },
  "structural_properties": {
    "avg_sentence_length": 14.3,
    "sentence_count": 45,
    "paragraph_count": 22,
    "flesch_kincaid_grade": 16.1,
    "flesch_reading_ease": 4.3,
    "definition_density": 0.05
  },
  "semantic_position": {
    "mpnet-2020": {
      "centroid_distance_cosine": 0.53,
      "centroid_distance_euclidean": 1.03,
      "nearest_known_distance_cosine": 0.41,
      "avg_distance_to_known_cosine": 0.55,
      "percentile_in_known": 87.1,
      "in_known_distribution_2sigma": true
    },
    "bge-2023": { "..." : "..." },
    "nomic-2024": { "..." : "..." },
    "gte-2024": { "..." : "..." },
    "cross_model_consistency": {
      "percentile_mean": 82.3,
      "percentile_std": 14.8,
      "percentile_range": 32.1
    }
  }
}
```

## Metrics Summary (39 total)

| Dimension | Count | Metrics |
|-----------|-------|---------|
| D1: Coherence | 2 | Perplexity, semantic consistency |
| D2: Domain Relevance | 2 | Keyword density, core keyword hits |
| D3: Lexical Profile | 6 | TTR, OOV rate, vocab overlap, technical density, hapax ratio, avg syllables |
| D4: Structural | 6 | Avg sentence length, sentence count, paragraph count, FK grade, FK ease, definition density |
| D5: Semantic Position | 23 | Per-model (×4): centroid dist (cos + euc), nearest dist, avg dist, percentile, 2σ flag; cross-model: mean, std, range |

## Citation

```bibtex
@article{ahmadpour2026characterizing,
  title={Characterizing {LLM} Scientific Concept Generation: A Multi-Dimensional Measurement Study},
  author={Ahmadpour, Jalil},
  year={2026},
  url={https://github.com/jalilahmadpour/llm-creativity-study}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

Generated text data is provided for research purposes. Outputs were generated by commercial LLM APIs (OpenAI, Anthropic) and may be subject to the respective providers' terms of service.
