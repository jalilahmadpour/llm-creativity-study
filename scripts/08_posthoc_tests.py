#!/usr/bin/env python3
"""
Stage 8: Post-Hoc Pairwise Comparisons (Dunn's Test)
======================================================
Computes pairwise comparisons with Bonferroni correction for
all metrics that showed significant Kruskal-Wallis results.

REQUIREMENTS:
    pip install scikit-posthocs pandas numpy tqdm

USAGE:
    python 08_posthoc_tests.py \
        --input with_semantic.jsonl \
        --output-dir results/

Outputs:
    results/posthoc_by_model.json
    results/posthoc_by_prompt.json
    results/posthoc_by_temperature.json
"""

import json
import os
import argparse
import logging
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

try:
    import scikit_posthocs as sp
    HAS_POSTHOCS = True
except ImportError:
    HAS_POSTHOCS = False
    log.warning("scikit-posthocs not installed. Using manual Dunn's test.")


METRICS = [
    'perplexity', 'semantic_consistency', 'type_token_ratio', 'oov_rate',
    'technical_term_density', 'hapax_legomena_ratio', 'avg_syllables',
    'avg_sentence_length', 'flesch_kincaid_grade', 'flesch_reading_ease',
    'definition_density', 'sentence_count', 'paragraph_count',
    'domain_keyword_density', 'domain_core_hits',
]

SEMANTIC_METRICS = [
    'centroid_distance_cosine', 'centroid_distance_euclidean',
    'nearest_known_distance_cosine', 'avg_distance_to_known_cosine',
    'percentile_in_known',
]

EMB_MODELS = ['mpnet-2020', 'bge-2023', 'nomic-2024', 'gte-2024']

CROSS_MODEL_METRICS = [
    'cross_model_percentile_mean', 'cross_model_percentile_std', 'cross_model_percentile_range',
]


def extract_metric(rec, metric_name):
    """Extract a metric value from a record."""
    # Check for semantic metrics with __ separator first
    if '__' in metric_name:
        idx = metric_name.rfind('__')
        base_metric = metric_name[:idx]
        emb_model = metric_name[idx+2:]
        sem = rec.get('semantic_position', {})
        if isinstance(sem, dict):
            model_data = sem.get(emb_model, {})
            if isinstance(model_data, dict) and base_metric in model_data:
                return model_data[base_metric]

    # Cross-model metrics
    if metric_name.startswith('cross_model_'):
        cm = rec.get('semantic_position', {}).get('cross_model_consistency', {})
        if isinstance(cm, dict):
            short = metric_name.replace('cross_model_', '')
            if short in cm:
                return cm[short]

    # Direct metrics in known sections
    for section in ['coherence', 'lexical_profile', 'structural_properties', 'domain_analysis']:
        sub = rec.get(section, {})
        if isinstance(sub, dict):
            if metric_name in sub:
                return sub[metric_name]
            for k, v in sub.items():
                if isinstance(v, dict) and metric_name in v:
                    return v[metric_name]

    # Top-level fallback
    if metric_name in rec:
        return rec[metric_name]

    return None


def dunn_test_manual(groups_dict, alpha=0.05):
    """Manual Dunn's test with Bonferroni correction."""
    group_names = list(groups_dict.keys())
    n_comparisons = len(group_names) * (len(group_names) - 1) // 2
    bonferroni_alpha = alpha / n_comparisons if n_comparisons > 0 else alpha

    # Combine all data for ranking
    all_vals = []
    all_groups = []
    for gn, vals in groups_dict.items():
        all_vals.extend(vals)
        all_groups.extend([gn] * len(vals))

    ranks = scipy_stats.rankdata(all_vals)
    N = len(all_vals)

    # Mean ranks per group
    group_mean_ranks = {}
    group_ns = {}
    idx = 0
    for gn, vals in groups_dict.items():
        n = len(vals)
        group_mean_ranks[gn] = np.mean(ranks[idx:idx+n])
        group_ns[gn] = n
        idx += n

    results = {}
    for g1, g2 in combinations(group_names, 2):
        n1, n2 = group_ns[g1], group_ns[g2]
        r1, r2 = group_mean_ranks[g1], group_mean_ranks[g2]

        # Dunn's z-statistic
        se = np.sqrt((N * (N + 1) / 12.0) * (1.0/n1 + 1.0/n2))
        z = abs(r1 - r2) / se if se > 0 else 0
        p = 2.0 * (1.0 - scipy_stats.norm.cdf(z))
        p_adj = min(p * n_comparisons, 1.0)

        results[f"{g1} vs {g2}"] = {
            "z": round(z, 4),
            "p_raw": round(p, 6),
            "p_adjusted": round(p_adj, 6),
            "significant": p_adj < alpha,
            "mean_rank_1": round(r1, 1),
            "mean_rank_2": round(r2, 1),
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Stage 8: Post-Hoc Tests")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load
    log.info(f"Loading {args.input}...")
    records = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    log.info(f"Loaded {len(records)} records")

    # Build full metric list
    all_metrics = list(METRICS)
    for emb in EMB_MODELS:
        for sm in SEMANTIC_METRICS:
            all_metrics.append(f"{sm}__{emb}")
    all_metrics.extend(CROSS_MODEL_METRICS)

    # Grouping factors
    groupings = {
        'by_model': lambda r: r.get('llm_model', 'unknown'),
        'by_prompt_type': lambda r: r.get('prompt_type', 'unknown'),
        'by_temperature': lambda r: f"t{r.get('temperature')}" if r.get('temperature') is not None else "tNone",
    }

    for group_name, group_fn in groupings.items():
        log.info(f"Processing {group_name}...")
        results = {}

        for metric in all_metrics:
            # Build groups
            groups = defaultdict(list)
            for rec in records:
                val = extract_metric(rec, metric)
                if val is not None and not np.isinf(val) and not np.isnan(val):
                    g = group_fn(rec)
                    groups[g].append(float(val))

            # Need at least 2 groups with 5+ values
            valid_groups = {k: v for k, v in groups.items() if len(v) >= 5}
            if len(valid_groups) < 2:
                continue

            # Kruskal-Wallis first
            group_values = list(valid_groups.values())
            try:
                h_stat, p_val = scipy_stats.kruskal(*group_values)
            except Exception:
                continue

            if p_val >= args.alpha:
                continue  # Only post-hoc if significant

            # Post-hoc
            posthoc = dunn_test_manual(valid_groups, alpha=args.alpha)

            # Medians
            medians = {k: round(float(np.median(v)), 4) for k, v in valid_groups.items()}

            results[metric] = {
                "kruskal_wallis_H": round(h_stat, 2),
                "kruskal_wallis_p": float(f"{p_val:.4e}"),
                "epsilon_squared": round(h_stat / (len(records) - 1), 4),
                "group_medians": medians,
                "pairwise_comparisons": posthoc,
                "n_significant_pairs": sum(1 for v in posthoc.values() if v['significant']),
                "n_total_pairs": len(posthoc),
            }

        # Save
        out_path = os.path.join(args.output_dir, f"posthoc_{group_name}.json")
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2, cls=NumpyEncoder)
        log.info(f"Saved {len(results)} metrics with post-hoc results → {out_path}")

        # Summary
        print(f"\n{'='*60}")
        print(f"  POST-HOC RESULTS: {group_name}")
        print(f"{'='*60}")
        for metric, info in sorted(results.items(), key=lambda x: -x[1]['epsilon_squared'])[:10]:
            sig = info['n_significant_pairs']
            tot = info['n_total_pairs']
            print(f"  ε²={info['epsilon_squared']:.4f}  {sig}/{tot} sig pairs  {metric}")

    print("\nDone.")


if __name__ == "__main__":
    main()
