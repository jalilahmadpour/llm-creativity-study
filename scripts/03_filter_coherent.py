#!/usr/bin/env python3
"""
Stage 3: Apply Coherence Filters
==================================
Reads Stage 2 output (with coherence metrics) and applies filters.
Produces:
  1. coherent.jsonl — records passing all filters (for downstream analysis)
  2. incoherent.jsonl — records that failed (for inspection)
  3. coherence_report.json — detailed filtering statistics

Thresholds (from Research Plan V4 §2.4):
  - perplexity < 100
  - grammar_errors_per_100w < 5
  - semantic_consistency > 0.3

USAGE:
    python 03_filter_coherent.py \
        --input with_coherence.jsonl \
        --output-dir filtered/ \
        --ppl-threshold 100 \
        --grammar-threshold 5 \
        --semantic-threshold 0.3

    # To explore different thresholds without re-computing coherence:
    python 03_filter_coherent.py --input with_coherence.jsonl --ppl-threshold 150
"""

import json
import argparse
import os
import sys
import logging
from collections import defaultdict, Counter
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def load_records(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_percentiles(values, percentiles=[5, 25, 50, 75, 95]):
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    result = {"count": n, "min": s[0], "max": s[-1], "mean": round(sum(s)/n, 3)}
    for p in percentiles:
        idx = int(n * p / 100)
        idx = min(idx, n - 1)
        result[f"p{p}"] = round(s[idx], 3)
    return result


def main():
    parser = argparse.ArgumentParser(description="Stage 3: Coherence Filtering")
    parser.add_argument("--input", required=True, help="Input JSONL with coherence metrics")
    parser.add_argument("--output-dir", default="filtered", help="Output directory")
    parser.add_argument("--ppl-threshold", type=float, default=100.0,
                        help="Max perplexity (default: 100)")
    parser.add_argument("--grammar-threshold", type=float, default=5.0,
                        help="Max grammar errors per 100 words (default: 5)")
    parser.add_argument("--semantic-threshold", type=float, default=0.3,
                        help="Min semantic consistency (default: 0.3)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load
    log.info(f"Loading {args.input}...")
    records = load_records(args.input)
    log.info(f"Loaded {len(records)} records")

    # ── Collect metrics ──────────────────────────────────────────────────
    thresholds = {
        "perplexity": ("lt", args.ppl_threshold),       # pass if < threshold
        "grammar_errors_per_100w": ("lt", args.grammar_threshold),  # pass if < threshold
        "semantic_consistency": ("gt", args.semantic_threshold),     # pass if > threshold
    }

    # Track per-record filtering
    coherent = []
    incoherent = []
    no_metrics = []  # failed/empty generations

    # Per-filter stats
    filter_pass = Counter()
    filter_fail = Counter()

    # Distributions for report
    all_ppls = []
    all_grams = []
    all_sems = []

    # By condition
    by_model = defaultdict(lambda: {"total": 0, "coherent": 0, "incoherent": 0, "no_metrics": 0})
    by_domain = defaultdict(lambda: {"total": 0, "coherent": 0, "incoherent": 0, "no_metrics": 0})
    by_prompt = defaultdict(lambda: {"total": 0, "coherent": 0, "incoherent": 0, "no_metrics": 0})

    for rec in records:
        coh = rec.get("coherence", {})
        model = rec.get("llm_model", "unknown")
        domain = rec.get("domain", "unknown")
        prompt_type = rec.get("prompt_type", "unknown")

        by_model[model]["total"] += 1
        by_domain[domain]["total"] += 1
        by_prompt[prompt_type]["total"] += 1

        # Check if coherence was computed
        if not coh.get("coherence_computed", False):
            no_metrics.append(rec)
            by_model[model]["no_metrics"] += 1
            by_domain[domain]["no_metrics"] += 1
            by_prompt[prompt_type]["no_metrics"] += 1
            continue

        # Collect distributions
        ppl = coh.get("perplexity")
        gram = coh.get("grammar_errors_per_100w")
        sem = coh.get("semantic_consistency")

        if ppl is not None and ppl != float("inf"):
            all_ppls.append(ppl)
        if gram is not None:
            all_grams.append(gram)
        if sem is not None:
            all_sems.append(sem)

        # Apply filters
        failed_filters = []
        passed_filters = []

        for metric_key, (direction, threshold) in thresholds.items():
            val = coh.get(metric_key)
            if val is None:
                # Missing metric — skip this filter entirely (don't penalize)
                continue

            if direction == "lt":
                if val < threshold:
                    passed_filters.append(metric_key)
                    filter_pass[metric_key] += 1
                else:
                    failed_filters.append(f"{metric_key}={val}")
                    filter_fail[metric_key] += 1
            elif direction == "gt":
                if val > threshold:
                    passed_filters.append(metric_key)
                    filter_pass[metric_key] += 1
                else:
                    failed_filters.append(f"{metric_key}={val}")
                    filter_fail[metric_key] += 1

        # Tag the record with filter results
        rec["coherence"]["filter_passed"] = len(failed_filters) == 0
        rec["coherence"]["failed_filters"] = failed_filters
        rec["coherence"]["passed_filters"] = passed_filters

        if len(failed_filters) == 0:
            coherent.append(rec)
            by_model[model]["coherent"] += 1
            by_domain[domain]["coherent"] += 1
            by_prompt[prompt_type]["coherent"] += 1
        else:
            incoherent.append(rec)
            by_model[model]["incoherent"] += 1
            by_domain[domain]["incoherent"] += 1
            by_prompt[prompt_type]["incoherent"] += 1

    # ── Write outputs ────────────────────────────────────────────────────

    coherent_path = os.path.join(args.output_dir, "coherent.jsonl")
    with open(coherent_path, "w") as f:
        for rec in coherent:
            f.write(json.dumps(rec) + "\n")
    log.info(f"Coherent records: {len(coherent)} → {coherent_path}")

    incoherent_path = os.path.join(args.output_dir, "incoherent.jsonl")
    with open(incoherent_path, "w") as f:
        for rec in incoherent:
            f.write(json.dumps(rec) + "\n")
    log.info(f"Incoherent records: {len(incoherent)} → {incoherent_path}")

    if no_metrics:
        no_metrics_path = os.path.join(args.output_dir, "no_metrics.jsonl")
        with open(no_metrics_path, "w") as f:
            for rec in no_metrics:
                f.write(json.dumps(rec) + "\n")
        log.info(f"No-metrics records: {len(no_metrics)} → {no_metrics_path}")

    # ── Build report ─────────────────────────────────────────────────────

    total_with_metrics = len(coherent) + len(incoherent)

    report = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "input_file": args.input,
            "thresholds": {
                "perplexity_max": args.ppl_threshold,
                "grammar_errors_per_100w_max": args.grammar_threshold,
                "semantic_consistency_min": args.semantic_threshold,
            },
        },
        "overview": {
            "total_records": len(records),
            "with_metrics": total_with_metrics,
            "no_metrics_empty_or_failed": len(no_metrics),
            "passed_all_filters": len(coherent),
            "failed_any_filter": len(incoherent),
            "coherence_rate": round(len(coherent) / total_with_metrics * 100, 1)
                if total_with_metrics > 0 else 0,
        },
        "per_filter": {
            metric: {
                "passed": filter_pass.get(metric, 0),
                "failed": filter_fail.get(metric, 0),
                "pass_rate": round(
                    filter_pass.get(metric, 0)
                    / (filter_pass.get(metric, 0) + filter_fail.get(metric, 0))
                    * 100, 1
                ) if (filter_pass.get(metric, 0) + filter_fail.get(metric, 0)) > 0 else 0,
            }
            for metric in thresholds
        },
        "distributions": {
            "perplexity": compute_percentiles(all_ppls),
            "grammar_errors_per_100w": compute_percentiles(all_grams),
            "semantic_consistency": compute_percentiles(all_sems),
        },
        "by_model": dict(by_model),
        "by_domain": dict(by_domain),
        "by_prompt_type": dict(by_prompt),
    }

    report_path = os.path.join(args.output_dir, "coherence_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"Report: {report_path}")

    # ── Print summary ────────────────────────────────────────────────────

    print()
    print("=" * 64)
    print("  COHERENCE FILTERING RESULTS")
    print("=" * 64)
    o = report["overview"]
    print(f"""
  Total records:          {o['total_records']:>6,}
  With coherence metrics: {o['with_metrics']:>6,}
  Empty/failed (skipped): {o['no_metrics_empty_or_failed']:>6,}
  ────────────────────────────────
  Passed ALL filters:     {o['passed_all_filters']:>6,}  ({o['coherence_rate']}%)
  Failed any filter:      {o['failed_any_filter']:>6,}
""")

    print("  Per-filter pass rates:")
    for metric, info in report["per_filter"].items():
        print(f"    {metric:30s}  {info['passed']:>5,} passed  "
              f"{info['failed']:>5,} failed  ({info['pass_rate']}%)")

    print()
    print("  Distributions of coherent outputs:")
    for metric, dist in report["distributions"].items():
        if dist:
            print(f"    {metric}: median={dist.get('p50','?')}, "
                  f"mean={dist.get('mean','?')}, "
                  f"range=[{dist.get('min','?')}, {dist.get('max','?')}]")

    print()
    print("  By model:")
    for model, info in sorted(report["by_model"].items()):
        rate = round(info["coherent"] / (info["coherent"] + info["incoherent"]) * 100, 1) \
            if (info["coherent"] + info["incoherent"]) > 0 else 0
        print(f"    {model:40s}  {info['coherent']:>5,}/{info['total']:>5,}  ({rate}%)")

    print()
    print(f"  Output directory: {args.output_dir}/")
    print(f"    coherent.jsonl     ({len(coherent)} records → next stage)")
    print(f"    incoherent.jsonl   ({len(incoherent)} records)")
    print(f"    coherence_report.json")
    print()


if __name__ == "__main__":
    main()
