#!/usr/bin/env python3
"""
Stage 7: Aggregation & Final Report
======================================
Reads the fully-enriched JSONL (with coherence, domain, lexical, structural,
and semantic metrics) and produces:

  1. final_report.json — complete statistical summary grouped by:
     - model, domain, prompt_type, temperature
     - All 5 characterization dimensions
     - Cross-model consistency
  2. distributions.json — full distributional data for plotting
  3. cross_comparisons.json — pairwise condition comparisons

This is the data that goes directly into the paper's results section.

USAGE:
    python 07_aggregate_report.py \
        --input with_semantic.jsonl \
        --output-dir results/
"""

import json
import os
import argparse
import logging
from collections import defaultdict
from datetime import datetime

import numpy as np
from scipy import stats as scipy_stats


class NumpyEncoder(json.JSONEncoder):
    """Handle numpy types in JSON serialization."""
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


def compute_distribution(values):
    """Compute comprehensive distribution statistics."""
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    return {
        "n": n,
        "mean": round(float(np.mean(s)), 4),
        "std": round(float(np.std(s)), 4),
        "min": round(s[0], 4),
        "p5": round(s[int(n*0.05)], 4),
        "p10": round(s[int(n*0.10)], 4),
        "p25": round(s[int(n*0.25)], 4),
        "median": round(s[int(n*0.50)], 4),
        "p75": round(s[int(n*0.75)], 4),
        "p90": round(s[int(n*0.90)], 4),
        "p95": round(s[int(n*0.95)], 4),
        "max": round(s[-1], 4),
        "iqr": round(s[int(n*0.75)] - s[int(n*0.25)], 4),
        "skew": round(float(scipy_stats.skew(s)), 4) if n > 2 else None,
        "kurtosis": round(float(scipy_stats.kurtosis(s)), 4) if n > 2 else None,
    }


def safe_get(rec, *keys, default=None):
    """Safely navigate nested dicts."""
    val = rec
    for k in keys:
        if isinstance(val, dict):
            val = val.get(k, default)
        else:
            return default
    return val


# ─── Metric Extractors ──────────────────────────────────────────────────────

METRICS = {
    # Dimension 1: Coherence
    "perplexity": lambda r: safe_get(r, "coherence", "perplexity"),
    "semantic_consistency": lambda r: safe_get(r, "coherence", "semantic_consistency"),

    # Dimension 2: Domain relevance
    "domain_keyword_density": lambda r: safe_get(r, "domain_analysis", "keywords", "total_density"),
    "domain_core_hits": lambda r: safe_get(r, "domain_analysis", "keywords", "core_hits"),

    # Dimension 3: Lexical profile
    "type_token_ratio": lambda r: safe_get(r, "lexical_profile", "type_token_ratio"),
    "oov_rate": lambda r: safe_get(r, "lexical_profile", "oov_rate"),
    "technical_term_density": lambda r: safe_get(r, "lexical_profile", "technical_term_density"),
    "hapax_legomena_ratio": lambda r: safe_get(r, "lexical_profile", "hapax_legomena_ratio"),
    "vocabulary_overlap": lambda r: safe_get(r, "lexical_profile", "vocabulary_overlap"),
    "avg_syllables": lambda r: safe_get(r, "lexical_profile", "avg_syllables_per_word"),

    # Dimension 4: Structural properties
    "avg_sentence_length": lambda r: safe_get(r, "structural_properties", "avg_sentence_length"),
    "flesch_kincaid_grade": lambda r: safe_get(r, "structural_properties", "flesch_kincaid_grade"),
    "flesch_reading_ease": lambda r: safe_get(r, "structural_properties", "flesch_reading_ease"),
    "definition_density": lambda r: safe_get(r, "structural_properties", "definition_density"),
    "sentence_count": lambda r: safe_get(r, "structural_properties", "sentence_count"),
    "paragraph_count": lambda r: safe_get(r, "structural_properties", "paragraph_count"),

    # Dimension 5: Semantic position (per embedding model — handled separately)
}

# Semantic metrics extracted per embedding model
SEMANTIC_METRICS = [
    "centroid_distance_cosine",
    "centroid_distance_euclidean",
    "nearest_known_distance_cosine",
    "avg_distance_to_known_cosine",
    "percentile_in_known",
]

EMBEDDING_MODEL_NAMES = ["mpnet-2020", "bge-2023", "nomic-2024", "gte-2024"]


def extract_all_metrics(rec):
    """Extract all metric values from a record."""
    result = {}

    # Non-semantic metrics
    for name, extractor in METRICS.items():
        val = extractor(rec)
        if val is not None and val != float("inf"):
            result[name] = float(val)

    # Semantic metrics per model
    sp = rec.get("semantic_position", {})
    for model_name in EMBEDDING_MODEL_NAMES:
        model_data = sp.get(model_name, {})
        for metric in SEMANTIC_METRICS:
            val = model_data.get(metric)
            if val is not None:
                result[f"{metric}__{model_name}"] = float(val)

    # Cross-model consistency
    consistency = sp.get("cross_model_consistency", {})
    for k in ["percentile_std", "percentile_range", "percentile_mean"]:
        val = consistency.get(k)
        if val is not None:
            result[f"cross_model_{k}"] = float(val)

    return result


def main():
    parser = argparse.ArgumentParser(description="Stage 7: Aggregation & Report")
    parser.add_argument("--input", required=True, help="Fully enriched JSONL")
    parser.add_argument("--output-dir", default="results", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load records
    log.info(f"Loading {args.input}...")
    records = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    log.info(f"Loaded {len(records)} records")

    # ── Group records by condition ───────────────────────────────────────
    groups = {
        "by_model": defaultdict(list),
        "by_domain": defaultdict(list),
        "by_prompt_type": defaultdict(list),
        "by_temperature": defaultdict(list),
        "by_model_x_domain": defaultdict(list),
        "by_model_x_prompt": defaultdict(list),
        "by_model_x_temperature": defaultdict(list),
    }

    all_metrics = []

    for rec in records:
        model = rec.get("llm_model", "unknown")
        domain = rec.get("domain", "unknown")
        prompt_type = rec.get("prompt_type", "unknown")
        temp = rec.get("temperature")
        temp_str = f"t{temp}" if temp is not None else "tNone"

        metrics = extract_all_metrics(rec)
        all_metrics.append(metrics)

        groups["by_model"][model].append(metrics)
        groups["by_domain"][domain].append(metrics)
        groups["by_prompt_type"][prompt_type].append(metrics)
        groups["by_temperature"][temp_str].append(metrics)
        groups["by_model_x_domain"][f"{model}|{domain}"].append(metrics)
        groups["by_model_x_prompt"][f"{model}|{prompt_type}"].append(metrics)
        groups["by_model_x_temperature"][f"{model}|{temp_str}"].append(metrics)

    # ── Compute distributions for each group ─────────────────────────────
    log.info("Computing distributions...")

    # Get all metric names from first record
    all_metric_names = sorted(set().union(*(m.keys() for m in all_metrics if m)))
    log.info(f"Total metrics: {len(all_metric_names)}")

    report = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "total_records": len(records),
            "metrics_computed": all_metric_names,
            "grouping_factors": list(groups.keys()),
        },
        "overall": {},
        "grouped": {},
    }

    # Overall distributions
    for metric_name in all_metric_names:
        values = [m[metric_name] for m in all_metrics if metric_name in m]
        dist = compute_distribution(values)
        if dist:
            report["overall"][metric_name] = dist

    # Grouped distributions
    for group_name, group_dict in groups.items():
        report["grouped"][group_name] = {}
        for condition, metrics_list in sorted(group_dict.items()):
            report["grouped"][group_name][condition] = {}
            for metric_name in all_metric_names:
                values = [m[metric_name] for m in metrics_list if metric_name in m]
                if values:
                    report["grouped"][group_name][condition][metric_name] = compute_distribution(values)

    # ── Cross-group comparisons (Kruskal-Wallis for each metric) ─────────
    log.info("Computing cross-group comparisons...")

    comparisons = {}
    for group_name in ["by_model", "by_domain", "by_prompt_type", "by_temperature"]:
        group_dict = groups[group_name]
        comparisons[group_name] = {}

        for metric_name in all_metric_names:
            group_values = []
            group_labels = []
            for condition, metrics_list in group_dict.items():
                values = [m[metric_name] for m in metrics_list if metric_name in m]
                if len(values) >= 5:
                    group_values.append(values)
                    group_labels.append(condition)

            if len(group_values) >= 2:
                try:
                    h_stat, p_val = scipy_stats.kruskal(*group_values)
                    comparisons[group_name][metric_name] = {
                        "test": "kruskal_wallis",
                        "H_statistic": round(h_stat, 4),
                        "p_value": float(f"{p_val:.6e}"),
                        "significant_005": p_val < 0.05,
                        "groups": group_labels,
                        "group_medians": {
                            label: round(float(np.median(vals)), 4)
                            for label, vals in zip(group_labels, group_values)
                        },
                    }
                except Exception:
                    pass

    # ── Write outputs ────────────────────────────────────────────────────

    # Main report
    report_path = os.path.join(args.output_dir, "final_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, cls=NumpyEncoder)
    log.info(f"Report: {report_path}")

    # Comparisons
    comp_path = os.path.join(args.output_dir, "cross_comparisons.json")
    with open(comp_path, "w") as f:
        json.dump(comparisons, f, indent=2, cls=NumpyEncoder)
    log.info(f"Comparisons: {comp_path}")

    # ── Print summary ────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  FINAL AGGREGATION REPORT")
    print("=" * 70)
    print(f"  Records:  {len(records)}")
    print(f"  Metrics:  {len(all_metric_names)}")
    print()

    # Key findings: which metrics differ significantly across models?
    print("  Significant differences across MODELS (p < 0.05):")
    model_comps = comparisons.get("by_model", {})
    sig_count = 0
    for metric, info in sorted(model_comps.items()):
        if info.get("significant_005"):
            sig_count += 1
            medians = info.get("group_medians", {})
            med_str = ", ".join(f"{k.split('/')[-1][:15]}={v}" for k, v in medians.items())
            print(f"    {metric:45s}  H={info['H_statistic']:>8.1f}  p={info['p_value']:.2e}")
    print(f"    ({sig_count}/{len(model_comps)} metrics show significant differences)")

    print()
    print("  Significant differences across PROMPT TYPES (p < 0.05):")
    prompt_comps = comparisons.get("by_prompt_type", {})
    sig_count = 0
    for metric, info in sorted(prompt_comps.items()):
        if info.get("significant_005"):
            sig_count += 1
    print(f"    ({sig_count}/{len(prompt_comps)} metrics show significant differences)")

    print()
    print(f"  Outputs:")
    print(f"    {report_path}")
    print(f"    {comp_path}")
    print()


if __name__ == "__main__":
    main()
