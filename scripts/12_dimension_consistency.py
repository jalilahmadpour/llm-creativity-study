#!/usr/bin/env python3
"""
Stage 12: Embedding-Dimension / Architecture Grouping
======================================================
Addresses Reviewer #5 Q7-Q8: does dimensionality/architecture dictate ranking?
Reuses pairwise Spearman rho from semantic_report.json, grouped by ambient
dimensionality (768 vs 1024) and release year.

USAGE
    python 12_dimension_consistency.py --semantic-report embeddings/semantic_report.json \
        --output results/dimension_consistency.json
"""
import json, argparse, os, logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
DIM = {"mpnet-2020": 768, "bge-2023": 1024, "nomic-2024": 768, "gte-2024": 1024}
YEAR = {"mpnet-2020": 2020, "bge-2023": 2023, "nomic-2024": 2024, "gte-2024": 2024}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semantic-report", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    sr = json.load(open(args.semantic_report))
    pw = sr["cross_model_consistency"]["pairwise_correlations"]
    same_dim, diff_dim, same_year, diff_year, per_pair = [], [], [], [], {}
    for k, v in pw.items():
        a, b = k.split("_vs_"); rho = v["spearman_rho"]
        per_pair[k] = {"rho": rho, "dim_a": DIM[a], "dim_b": DIM[b], "year_a": YEAR[a],
                       "year_b": YEAR[b], "dim_group": "same_dim" if DIM[a] == DIM[b] else "diff_dim",
                       "year_group": "same_year" if YEAR[a] == YEAR[b] else "diff_year"}
        (same_dim if DIM[a] == DIM[b] else diff_dim).append(rho)
        (same_year if YEAR[a] == YEAR[b] else diff_year).append(rho)

    def summ(vals):
        return None if not vals else {"n": len(vals), "mean": float(sum(vals) / len(vals)),
                                      "min": float(min(vals)), "max": float(max(vals))}
    report = {"per_pair": per_pair,
              "by_dim_group": {"same_dim_768_or_1024": summ(same_dim), "different_dim": summ(diff_dim)},
              "by_year_group": {"same_year": summ(same_year), "different_year": summ(diff_year)}}
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump(report, open(args.output, "w"), indent=2)
    log.info(f"Wrote {args.output}")
    log.info(f"same-dim mean rho={report['by_dim_group']['same_dim_768_or_1024']['mean']:.3f} "
             f"diff-dim mean rho={report['by_dim_group']['different_dim']['mean']:.3f}")


if __name__ == "__main__":
    main()
