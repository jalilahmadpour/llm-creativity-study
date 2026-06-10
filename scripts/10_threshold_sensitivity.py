#!/usr/bin/env python3
"""
Stage 10: Coherence-Threshold Sensitivity Analysis
===================================================
Addresses Reviewer #4 Q3 and Reviewer #6 (post-hoc threshold tuning).
Re-applies several semantic-consistency thresholds to the already-enriched
with_semantic.jsonl and re-runs Kruskal-Wallis on headline metrics, so the
reviewer can see whether headline cross-model findings depend on the threshold.
No re-embedding or re-scoring.

USAGE
    python 10_threshold_sensitivity.py --semantic-jsonl with_semantic.jsonl \
        --output results/threshold_sensitivity.json --thresholds 0.10 0.15 0.20 0.25 0.30
"""
import json, argparse, logging, os
from collections import defaultdict
import numpy as np
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
HEADLINE = [("paragraph_count", "structural_properties.paragraph_count"),
            ("sentence_count", "structural_properties.sentence_count"),
            ("avg_sentence_length", "structural_properties.avg_sentence_length"),
            ("semantic_consistency", "coherence.semantic_consistency"),
            ("flesch_kincaid_grade", "structural_properties.flesch_kincaid_grade"),
            ("type_token_ratio", "lexical_profile.type_token_ratio"),
            ("technical_term_density", "lexical_profile.technical_term_density"),
            ("cross_model_percentile_mean", "semantic_position.cross_model_consistency.percentile_mean")]


def get_nested(d, dotted):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semantic-jsonl", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.10, 0.15, 0.20, 0.25, 0.30])
    args = ap.parse_args()

    records = [json.loads(l) for l in open(args.semantic_jsonl) if l.strip()]
    log.info(f"Loaded {len(records)} records")
    report = {"thresholds": {}}
    for t in args.thresholds:
        kept = [r for r in records if r.get("coherence", {}).get("semantic_consistency", 0) >= t]
        n = len(kept)
        if n < 10:
            log.warning(f"Threshold {t}: only {n}; skipping"); continue
        log.info(f"Threshold {t}: kept {n}/{len(records)} ({100*n/len(records):.1f}%)")
        block = {"n_retained": n, "pct_retained": 100 * n / len(records), "per_metric": {}}
        for label, path in HEADLINE:
            vbm = defaultdict(list)
            for r in kept:
                v = get_nested(r, path)
                if v is not None:
                    vbm[r["llm_model"]].append(v)
            if len(vbm) < 2:
                continue
            try:
                H, p = stats.kruskal(*vbm.values())
            except ValueError:
                H, p = float("nan"), float("nan")
            block["per_metric"][label] = {"H": float(H), "p_value": float(p),
                                          "epsilon_squared": float(H / (n - 1)) if n > 1 else float("nan"),
                                          "medians_by_model": {m: float(np.median(v)) for m, v in vbm.items()}}
        report["thresholds"][f"{t:.2f}"] = block
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump(report, open(args.output, "w"), indent=2)
    log.info(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
