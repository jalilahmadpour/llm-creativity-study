#!/usr/bin/env python3
"""
Stage 11: Within-Model Temperature Correlations
================================================
Addresses Reviewer #5 Q6: does perplexity's rise with temperature correlate
with a change in technical term density (and other lexical metrics)?
Computes Spearman correlations within a single model (default GPT-4.1).

USAGE
    python 11_temperature_correlation.py --semantic-jsonl with_semantic.jsonl \
        --output results/temperature_correlations.json --model gpt-4.1
"""
import json, argparse, logging, os
from collections import defaultdict
import numpy as np
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
METRICS = [("perplexity", "coherence.perplexity"),
           ("technical_term_density", "lexical_profile.technical_term_density"),
           ("type_token_ratio", "lexical_profile.type_token_ratio"),
           ("hapax_legomena_ratio", "lexical_profile.hapax_legomena_ratio"),
           ("oov_rate", "lexical_profile.oov_rate"),
           ("avg_syllables", "lexical_profile.avg_syllables"),
           ("flesch_kincaid_grade", "structural_properties.flesch_kincaid_grade"),
           ("flesch_reading_ease", "structural_properties.flesch_reading_ease"),
           ("avg_sentence_length", "structural_properties.avg_sentence_length"),
           ("semantic_consistency", "coherence.semantic_consistency")]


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
    ap.add_argument("--model", default="gpt-4.1")
    args = ap.parse_args()
    rows = []
    for l in open(args.semantic_jsonl):
        if not l.strip():
            continue
        r = json.loads(l)
        if args.model not in r.get("llm_model", ""):
            continue
        t = r.get("temperature")
        if t is None:
            continue
        row = {"temperature": float(t)}; ok = True
        for label, path in METRICS:
            v = get_nested(r, path)
            if v is None:
                ok = False; break
            row[label] = float(v)
        if ok:
            rows.append(row)
    log.info(f"Retained {len(rows)} records for '{args.model}'")
    if len(rows) < 30:
        log.error("Too few records; aborting"); return
    temps = np.array([r["temperature"] for r in rows])
    ppl = np.array([r["perplexity"] for r in rows])
    report = {"metadata": {"model_filter": args.model, "n_records": len(rows),
                           "temperatures_present": sorted(set(temps.tolist()))},
              "correlations_with_temperature": {}, "correlations_with_perplexity": {},
              "medians_by_temperature": {}}
    for label, _ in METRICS:
        v = np.array([r[label] for r in rows]); rho, p = stats.spearmanr(temps, v)
        report["correlations_with_temperature"][label] = {"spearman_rho": float(rho), "p_value": float(p)}
    for label, _ in METRICS:
        if label == "perplexity":
            continue
        v = np.array([r[label] for r in rows]); rho, p = stats.spearmanr(ppl, v)
        report["correlations_with_perplexity"][label] = {"spearman_rho": float(rho), "p_value": float(p)}
    by_t = defaultdict(list)
    for r in rows:
        by_t[r["temperature"]].append(r)
    for t in sorted(by_t):
        blk = {"n": len(by_t[t])}
        for label, _ in METRICS:
            vals = [r[label] for r in by_t[t]]
            blk[label] = {"median": float(np.median(vals)), "mean": float(np.mean(vals)), "sd": float(np.std(vals))}
        report["medians_by_temperature"][f"t{t:.1f}"] = blk
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump(report, open(args.output, "w"), indent=2)
    log.info(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
