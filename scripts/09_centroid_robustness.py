#!/usr/bin/env python3
"""
Stage 9: Centroid Robustness Analysis
======================================
Addresses Reviewer #4 Q1, Reviewer #5 Q4-Q5, Reviewer #6 calibration concerns.
Uses the CACHED embeddings written by Stage 6 (no new API calls, no re-embedding).

(1) Leave-k-out bootstrap of centroid stability per (domain, embedding model).
(2) Shuffled-domain baseline (Reviewer #5 Q5).
(3) Effective dimensionality via participation ratio of the calibration set.

USAGE
    python 09_centroid_robustness.py --embeddings-dir embeddings/ \
        --semantic-jsonl with_semantic.jsonl --output results/robustness_report.json \
        --n-bootstrap 1000 --leave-out 6 --seed 42
"""
import os, json, argparse, logging
from pathlib import Path
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
MODELS = ["mpnet-2020", "bge-2023", "nomic-2024", "gte-2024"]
DOMAINS = ["physics", "biology", "mathematics", "philosophy", "economics"]


def cosine_distance(a, b):
    a = a / (np.linalg.norm(a) + 1e-12); b = b / (np.linalg.norm(b) + 1e-12)
    return float(1.0 - np.dot(a, b))


def normalize(v):
    return v / (np.linalg.norm(v) + 1e-12)


def centroid_of(embs):
    return normalize(embs.mean(axis=0))


def participation_ratio(embs):
    embs_c = embs - embs.mean(axis=0)
    s = np.linalg.svd(embs_c, compute_uv=False); s2 = s ** 2
    return float((s2.sum()) ** 2 / (s2 ** 2).sum())


def percentile_rank(cal_dists, gen_distance):
    n = len(cal_dists)
    if n == 0:
        return None
    return 100.0 * (cal_dists <= gen_distance).sum() / n


def load_model_data(emb_dir, model_name, gen_id_to_domain):
    md = Path(emb_dir) / model_name
    gen_emb = np.load(md / "generation_embeddings.npy")
    gen_ids = json.load(open(md / "generation_ids.json"))
    gen_emb = np.stack([normalize(e) for e in gen_emb])
    cal_by_domain = {}
    for d in DOMAINS:
        p = md / f"calibration_{d}.npy"
        if p.exists():
            cal_by_domain[d] = np.stack([normalize(e) for e in np.load(p)])
        else:
            log.warning(f"Missing calibration file: {p}")
    gen_domains = [gen_id_to_domain.get(g) for g in gen_ids]
    return gen_emb, gen_ids, gen_domains, cal_by_domain


def bootstrap_centroid(cal, n_boot, leave_out, rng):
    n = cal.shape[0]; full = centroid_of(cal); keep = n - leave_out
    sims = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n, size=keep, replace=False)
        sims[b] = 1.0 - cosine_distance(centroid_of(cal[idx]), full)
    return float(sims.mean()), float(sims.std()), float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))


def percentile_drift(gen_in, cal, n_boot, leave_out, rng):
    full_c = centroid_of(cal)
    cal_d_full = np.array([cosine_distance(e, full_c) for e in cal])
    full_pct = np.array([percentile_rank(cal_d_full, cosine_distance(g, full_c)) for g in gen_in])
    n = cal.shape[0]; keep = n - leave_out; diffs = []
    for b in range(n_boot):
        idx = rng.choice(n, size=keep, replace=False); cs = cal[idx]; c_b = centroid_of(cs)
        cal_d = np.array([cosine_distance(e, c_b) for e in cs])
        bp = np.array([percentile_rank(cal_d, cosine_distance(g, c_b)) for g in gen_in])
        diffs.append(np.abs(bp - full_pct))
    diffs = np.concatenate(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 95))


def shuffled_baseline(gen_emb, gen_domains, cal_by_domain, rng):
    true_c = {d: centroid_of(c) for d, c in cal_by_domain.items()}
    all_cal = np.concatenate([cal_by_domain[d] for d in DOMAINS], axis=0)
    labels = np.concatenate([[d] * len(cal_by_domain[d]) for d in DOMAINS])
    perm = rng.permutation(labels)
    perm_c = {d: centroid_of(all_cal[perm == d]) for d in DOMAINS}
    others = {d: [x for x in DOMAINS if x != d] for d in DOMAINS}
    td, wd, pd = [], [], []
    for g, dom in zip(gen_emb, gen_domains):
        if dom not in true_c:
            continue
        td.append(cosine_distance(g, true_c[dom]))
        wd.append(cosine_distance(g, true_c[rng.choice(others[dom])]))
        pd.append(cosine_distance(g, perm_c[dom]))
    return {"n": len(td), "true_mean": float(np.mean(td)), "true_median": float(np.median(td)),
            "wrong_domain_mean": float(np.mean(wd)), "wrong_domain_median": float(np.median(wd)),
            "permuted_mean": float(np.mean(pd)), "permuted_median": float(np.median(pd)),
            "true_lt_wrong_pct": float(100.0 * np.mean(np.array(td) < np.array(wd)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", required=True)
    ap.add_argument("--semantic-jsonl", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--leave-out", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    gid2dom = {}
    with open(args.semantic_jsonl) as f:
        for line in f:
            r = json.loads(line); gid2dom[r["generation_id"]] = r["domain"]

    report = {"metadata": {"n_bootstrap": args.n_bootstrap, "leave_out": args.leave_out,
                           "seed": args.seed, "n_calibration_per_domain": 31},
              "bootstrap_stability": {}, "shuffled_baseline": {}, "effective_dim": {}}
    for m in MODELS:
        log.info(f"=== {m} ===")
        try:
            gen_emb, gen_ids, gen_domains, cal = load_model_data(args.embeddings_dir, m, gid2dom)
        except FileNotFoundError as e:
            log.warning(f"Skipping {m}: {e}"); continue
        report["bootstrap_stability"][m] = {}; report["effective_dim"][m] = {}
        for d in DOMAINS:
            if d not in cal:
                continue
            ms, ss, lo, hi = bootstrap_centroid(cal[d], args.n_bootstrap, args.leave_out, rng)
            gd = np.array([g for g, dd in zip(gen_emb, gen_domains) if dd == d])
            md, p95 = percentile_drift(gd, cal[d], min(200, args.n_bootstrap), args.leave_out, rng)
            pr = participation_ratio(cal[d])
            report["bootstrap_stability"][m][d] = {
                "centroid_cosine_sim_to_full": {"mean": ms, "std": ss, "ci95_lower": lo, "ci95_upper": hi},
                "per_generation_percentile_abs_drift": {"mean": md, "p95": p95}}
            report["effective_dim"][m][d] = {"n_concepts": int(cal[d].shape[0]),
                                             "ambient_dim": int(cal[d].shape[1]), "participation_ratio": pr}
            log.info(f"  {d}: sim={ms:.4f} CI[{lo:.4f},{hi:.4f}] drift={md:.2f} PR={pr:.1f}")
        report["shuffled_baseline"][m] = shuffled_baseline(gen_emb, gen_domains, cal, rng)
        b = report["shuffled_baseline"][m]
        log.info(f"  true={b['true_mean']:.4f} wrong={b['wrong_domain_mean']:.4f} "
                 f"perm={b['permuted_mean']:.4f} true<wrong={b['true_lt_wrong_pct']:.1f}%")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump(report, open(args.output, "w"), indent=2)
    log.info(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
