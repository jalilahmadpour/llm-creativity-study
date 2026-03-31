#!/usr/bin/env python3
"""
Stage 6: Semantic Position Analysis (4 Embedding Models)
==========================================================
The core of the multi-dimensional characterization. For each record:
  1. Embed with 4 models (mpnet-2020, bge-2023, nomic-2024, gte-2024)
  2. Embed calibration concepts (known, novel, controls) per domain
  3. Compute semantic position metrics per model:
     - centroid_distance_cosine / euclidean to domain control centroid
     - nearest_known_distance (to closest calibration concept)
     - nearest_known_id (which concept)
     - avg_distance_to_known (mean distance to all calibration concepts)
     - percentile_in_known (where does this output fall in calibration distribution)
     - in_known_distribution (within 2σ?)
  4. Compute cross-model consistency (rank correlation of distances)

Outputs:
  - embeddings/{model_name}/generation_embeddings.npy + ids.json
  - embeddings/{model_name}/calibration_embeddings.npy
  - with_semantic.jsonl — records with semantic metrics appended
  - semantic_report.json — summary statistics

REQUIREMENTS:
    pip install sentence-transformers torch numpy scipy tqdm

USAGE:
    python 06_semantic_position.py \
        --input with_lexical_structural.jsonl \
        --output with_semantic.jsonl \
        --calibration calibration_concepts.json \
        --embeddings-dir embeddings/ \
        --device auto \
        --batch-size 32

RUNTIME: ~30-60 min on GPU (4 models × ~6700 records × ~250 calibration)
         ~4-8 hours on CPU

Author: Analysis pipeline for LLM Creativity Study V4
"""

import json
import os
import argparse
import logging
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
from scipy import stats as scipy_stats
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─── Model Registry ─────────────────────────────────────────────────────────

EMBEDDING_MODELS = [
    {
        "name": "mpnet-2020",
        "model_id": "sentence-transformers/all-mpnet-base-v2",
        "year": 2020,
        "dimensions": 768,
        "prefix": None,  # No special prefix needed
    },
    {
        "name": "bge-2023",
        "model_id": "BAAI/bge-large-en-v1.5",
        "year": 2023,
        "dimensions": 1024,
        "prefix": None,  # bge recommends "Represent this sentence: " but
                         # for consistency we skip prefixes
    },
    {
        "name": "nomic-2024",
        "model_id": "nomic-ai/nomic-embed-text-v1.5",
        "year": 2024,
        "dimensions": 768,
        "prefix": "search_document: ",  # nomic requires task prefix
    },
    {
        "name": "gte-2024",
        "model_id": "Alibaba-NLP/gte-large-en-v1.5",
        "year": 2024,
        "dimensions": 1024,
        "prefix": None,
        "trust_remote_code":True
    },
]


# ─── Embedding Engine ───────────────────────────────────────────────────────

class EmbeddingEngine:
    """Manage loading and encoding with a single model at a time."""

    def __init__(self, device="cpu"):
        self.device = device
        self.model = None
        self.model_name = None

    def load_model(self, model_info: dict):
        """Load a sentence-transformer model."""
        from sentence_transformers import SentenceTransformer

        model_id = model_info["model_id"]
        name = model_info["name"]

        if self.model_name == name:
            return  # Already loaded

        # Free previous model
        if self.model is not None:
            del self.model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        log.info(f"Loading embedding model: {name} ({model_id})")
        kwargs = {"device": self.device}

        # nomic requires trust_remote_code
        if "nomic" in model_id:
            kwargs["trust_remote_code"] = True
        if "gte" in model_id:
            kwargs["trust_remote_code"] = True            

        self.model = SentenceTransformer(model_id, **kwargs)
        self.model_name = name
        self.prefix = model_info.get("prefix")

    def encode(self, texts: list, batch_size=32, show_progress=True) -> np.ndarray:
        """Encode a list of texts into embeddings."""
        if self.prefix:
            texts = [self.prefix + t for t in texts]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2 normalize for cosine = dot product
        )
        return embeddings


# ─── Distance Computations ──────────────────────────────────────────────────

def cosine_distance(a, b):
    """Cosine distance between two normalized vectors."""
    sim = np.dot(a, b)
    return float(1.0 - sim)


def euclidean_distance(a, b):
    """Euclidean distance."""
    return float(np.linalg.norm(a - b))


def compute_semantic_metrics(
    gen_embedding: np.ndarray,
    calibration_embeddings: np.ndarray,
    calibration_ids: list,
    centroid: np.ndarray,
    known_distances_to_centroid: np.ndarray,
) -> dict:
    """Compute all semantic position metrics for one generation."""

    # Distances to centroid
    cos_dist = cosine_distance(gen_embedding, centroid)
    euc_dist = euclidean_distance(gen_embedding, centroid)

    # Distances to each calibration concept
    cos_dists_to_cal = [cosine_distance(gen_embedding, c) for c in calibration_embeddings]
    euc_dists_to_cal = [euclidean_distance(gen_embedding, c) for c in calibration_embeddings]

    # Nearest known concept
    nearest_idx = int(np.argmin(cos_dists_to_cal))
    nearest_id = calibration_ids[nearest_idx] if nearest_idx < len(calibration_ids) else "unknown"
    nearest_cos = cos_dists_to_cal[nearest_idx]
    nearest_euc = euc_dists_to_cal[nearest_idx]

    # Average distance to known
    avg_cos = float(np.mean(cos_dists_to_cal))
    avg_euc = float(np.mean(euc_dists_to_cal))

    # Percentile in known distribution (where does this generation's
    # centroid distance rank among calibration concepts' centroid distances?)
    if len(known_distances_to_centroid) > 0:
        percentile = float(scipy_stats.percentileofscore(
            known_distances_to_centroid, cos_dist, kind="rank"
        ))
    else:
        percentile = None

    # Within 2σ of known distribution?
    if len(known_distances_to_centroid) > 1:
        mean_d = np.mean(known_distances_to_centroid)
        std_d = np.std(known_distances_to_centroid)
        in_dist = bool(cos_dist <= mean_d + 2 * std_d)
    else:
        in_dist = None

    return {
        "centroid_distance_cosine": round(cos_dist, 6),
        "centroid_distance_euclidean": round(euc_dist, 6),
        "nearest_known_distance_cosine": round(nearest_cos, 6),
        "nearest_known_distance_euclidean": round(nearest_euc, 6),
        "nearest_known_id": nearest_id,
        "avg_distance_to_known_cosine": round(avg_cos, 6),
        "avg_distance_to_known_euclidean": round(avg_euc, 6),
        "percentile_in_known": round(percentile, 2) if percentile is not None else None,
        "in_known_distribution_2sigma": in_dist,
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Stage 6: Semantic Position Analysis")
    parser.add_argument("--input", required=True, help="Input JSONL")
    parser.add_argument("--output", required=True, help="Output JSONL with semantic metrics")
    parser.add_argument("--calibration", required=True, help="calibration_concepts.json")
    parser.add_argument("--embeddings-dir", default="embeddings",
                        help="Directory to save/load embedding arrays")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--models", nargs="*", default=None,
                        help="Specific model names to run (default: all 4)")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    log.info(f"Device: {device}")

    os.makedirs(args.embeddings_dir, exist_ok=True)

    # Select models
    if args.models:
        models = [m for m in EMBEDDING_MODELS if m["name"] in args.models]
    else:
        models = EMBEDDING_MODELS
    log.info(f"Using {len(models)} embedding models: {[m['name'] for m in models]}")

    # ── Load records ─────────────────────────────────────────────────────
    log.info(f"Loading {args.input}...")
    records = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    log.info(f"Loaded {len(records)} records")

    if args.limit:
        records = records[:args.limit]
        log.info(f"Limited to {args.limit}")

    # Extract texts and IDs
    gen_texts = []
    gen_ids = []
    gen_domains = []
    for rec in records:
        text = rec.get("raw_response", "").strip()
        # Use first ~500 words for embedding (models have token limits)
        truncated = " ".join(text.split()[:500])
        gen_texts.append(truncated if truncated else "empty")
        gen_ids.append(rec.get("generation_id", ""))
        gen_domains.append(rec.get("domain", "unknown"))

    # ── Load calibration concepts ────────────────────────────────────────
    log.info(f"Loading calibration: {args.calibration}")
    with open(args.calibration) as f:
        calibration = json.load(f)

    # Build calibration texts per domain
    # Actual structure: {metadata: {...}, control_concepts: {domain: [...]},
    #                    known_concepts: {domain: [...]}, novel_concepts: {domain: [...]}}
    cal_by_domain = {}
    concept_types = ["control_concepts", "known_concepts", "novel_concepts"]

    for ctype in concept_types:
        if ctype not in calibration:
            continue
        for domain, entries in calibration[ctype].items():
            if domain not in cal_by_domain:
                cal_by_domain[domain] = []
            for entry in entries:
                name = entry.get("name", "") if isinstance(entry, dict) else str(entry)
                desc = entry.get("description", "") if isinstance(entry, dict) else ""
                text = f"{name}: {desc}" if desc else name
                cal_by_domain[domain].append({
                    "id": name,
                    "text": text,
                    "type": ctype.replace("_concepts", ""),
                })

    for domain, items in cal_by_domain.items():
        log.info(f"  {domain}: {len(items)} calibration concepts")

    # ── Process each embedding model ─────────────────────────────────────
    engine = EmbeddingEngine(device=device)

    # Store per-model metrics for cross-model consistency
    per_model_distances = {}  # {model_name: [centroid_distance_per_record]}

    for model_info in models:
        model_name = model_info["name"]
        model_dir = os.path.join(args.embeddings_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)

        log.info(f"\n{'='*60}")
        log.info(f"Processing model: {model_name}")
        log.info(f"{'='*60}")

        # Check for cached embeddings
        gen_emb_path = os.path.join(model_dir, "generation_embeddings.npy")
        gen_ids_path = os.path.join(model_dir, "generation_ids.json")

        if os.path.exists(gen_emb_path) and os.path.exists(gen_ids_path):
            log.info(f"Loading cached generation embeddings from {gen_emb_path}")
            gen_embeddings = np.load(gen_emb_path)
            with open(gen_ids_path) as f:
                cached_ids = json.load(f)
            if cached_ids == gen_ids and len(gen_embeddings) == len(gen_ids):
                log.info(f"Cache valid: {len(gen_embeddings)} embeddings")
            else:
                log.info("Cache mismatch, re-computing...")
                gen_embeddings = None
        else:
            gen_embeddings = None

        if gen_embeddings is None:
            engine.load_model(model_info)
            log.info(f"Encoding {len(gen_texts)} generation texts...")
            gen_embeddings = engine.encode(gen_texts, batch_size=args.batch_size)
            np.save(gen_emb_path, gen_embeddings)
            with open(gen_ids_path, "w") as f:
                json.dump(gen_ids, f)
            log.info(f"Saved: {gen_emb_path}")

        # Embed calibration concepts per domain
        cal_embeddings = {}  # {domain: np.array}
        cal_ids_map = {}     # {domain: [id, ...]}

        for domain, cal_items in cal_by_domain.items():
            cal_emb_path = os.path.join(model_dir, f"calibration_{domain}.npy")

            if os.path.exists(cal_emb_path):
                cal_embeddings[domain] = np.load(cal_emb_path)
                cal_ids_map[domain] = [c["id"] for c in cal_items]
            else:
                if engine.model_name != model_name:
                    engine.load_model(model_info)
                cal_texts = [c["text"] for c in cal_items]
                embs = engine.encode(cal_texts, batch_size=64, show_progress=False)
                np.save(cal_emb_path, embs)
                cal_embeddings[domain] = embs
                cal_ids_map[domain] = [c["id"] for c in cal_items]

        # Compute centroids and known-distance distributions per domain
        domain_centroids = {}
        domain_known_dists = {}  # distances of calibration concepts to their centroid

        for domain in cal_embeddings:
            embs = cal_embeddings[domain]
            centroid = embs.mean(axis=0)
            centroid = centroid / np.linalg.norm(centroid)  # Normalize
            domain_centroids[domain] = centroid

            # Distances of calibration concepts to centroid
            dists = [cosine_distance(e, centroid) for e in embs]
            domain_known_dists[domain] = np.array(dists)

        # Save centroids
        for domain, centroid in domain_centroids.items():
            np.save(os.path.join(model_dir, f"centroid_{domain}.npy"), centroid)

        # Compute metrics for each generation
        log.info(f"Computing semantic metrics for {len(records)} records...")
        model_distances = []

        for i, rec in enumerate(tqdm(records, desc=f"Metrics ({model_name})")):
            domain = gen_domains[i]
            gen_emb = gen_embeddings[i]

            if domain in cal_embeddings:
                metrics = compute_semantic_metrics(
                    gen_embedding=gen_emb,
                    calibration_embeddings=cal_embeddings[domain],
                    calibration_ids=cal_ids_map[domain],
                    centroid=domain_centroids[domain],
                    known_distances_to_centroid=domain_known_dists[domain],
                )
            else:
                metrics = {"error": f"No calibration data for domain '{domain}'"}

            # Store in record under semantic_position.{model_name}
            if "semantic_position" not in rec:
                rec["semantic_position"] = {}
            rec["semantic_position"][model_name] = metrics

            model_distances.append(metrics.get("centroid_distance_cosine", None))

        per_model_distances[model_name] = model_distances

    # ── Cross-model consistency ──────────────────────────────────────────
    log.info("Computing cross-model consistency...")

    model_names = list(per_model_distances.keys())
    if len(model_names) >= 2:
        # Compute pairwise Spearman rank correlation of centroid distances
        correlations = {}
        for i in range(len(model_names)):
            for j in range(i+1, len(model_names)):
                m1, m2 = model_names[i], model_names[j]
                d1 = per_model_distances[m1]
                d2 = per_model_distances[m2]

                # Filter None values
                valid = [(a, b) for a, b in zip(d1, d2) if a is not None and b is not None]
                if len(valid) > 10:
                    v1, v2 = zip(*valid)
                    rho, pval = scipy_stats.spearmanr(v1, v2)
                    correlations[f"{m1}_vs_{m2}"] = {
                        "spearman_rho": round(rho, 4),
                        "p_value": float(f"{pval:.2e}"),
                        "n": len(valid),
                    }

        # Per-record consistency: for each record, compute variance of
        # percentile ranks across models
        per_record_consistency = []
        for i in range(len(records)):
            percentiles = []
            for mn in model_names:
                sp = records[i].get("semantic_position", {}).get(mn, {})
                p = sp.get("percentile_in_known")
                if p is not None:
                    percentiles.append(p)
            if len(percentiles) >= 2:
                per_record_consistency.append(float(np.std(percentiles)))

        consistency_info = {
            "pairwise_correlations": correlations,
            "per_record_percentile_std": {
                "mean": round(float(np.mean(per_record_consistency)), 2)
                    if per_record_consistency else None,
                "median": round(float(np.median(per_record_consistency)), 2)
                    if per_record_consistency else None,
                "n": len(per_record_consistency),
            },
        }
    else:
        consistency_info = {"note": "Need 2+ models for cross-model consistency"}

    # Add consistency to each record
    for rec in records:
        rec["semantic_position"]["cross_model_consistency"] = {}
        percentiles = []
        for mn in model_names:
            sp = rec.get("semantic_position", {}).get(mn, {})
            p = sp.get("percentile_in_known")
            if p is not None:
                percentiles.append(p)
        if len(percentiles) >= 2:
            rec["semantic_position"]["cross_model_consistency"] = {
                "percentile_std": round(float(np.std(percentiles)), 2),
                "percentile_range": round(max(percentiles) - min(percentiles), 2),
                "percentile_mean": round(float(np.mean(percentiles)), 2),
            }

    # ── Write output ─────────────────────────────────────────────────────
    log.info(f"Writing {args.output}...")
    with open(args.output, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # ── Report ───────────────────────────────────────────────────────────
    report = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "models_used": [m["name"] for m in models],
            "total_records": len(records),
            "calibration_domains": list(cal_by_domain.keys()),
            "calibration_counts": {d: len(v) for d, v in cal_by_domain.items()},
        },
        "cross_model_consistency": consistency_info,
        "per_model_summary": {},
    }

    # Per-model distribution summaries
    for mn in model_names:
        dists = [d for d in per_model_distances[mn] if d is not None]
        if dists:
            s = sorted(dists)
            n = len(s)
            report["per_model_summary"][mn] = {
                "centroid_distance_cosine": {
                    "count": n,
                    "mean": round(float(np.mean(s)), 4),
                    "std": round(float(np.std(s)), 4),
                    "min": round(s[0], 4),
                    "p5": round(s[int(n*0.05)], 4),
                    "p25": round(s[int(n*0.25)], 4),
                    "median": round(s[int(n*0.5)], 4),
                    "p75": round(s[int(n*0.75)], 4),
                    "p95": round(s[int(n*0.95)], 4),
                    "max": round(s[-1], 4),
                }
            }

    report_path = os.path.join(args.embeddings_dir, "semantic_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Print summary
    print()
    print("=" * 70)
    print("  SEMANTIC POSITION ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"  Records processed: {len(records)}")
    print(f"  Models: {', '.join(model_names)}")
    print()
    print("  Centroid distance distributions (cosine):")
    for mn, info in report["per_model_summary"].items():
        d = info["centroid_distance_cosine"]
        print(f"    {mn:15s}  median={d['median']}, mean={d['mean']}, "
              f"range=[{d['min']}, {d['max']}]")

    if "pairwise_correlations" in consistency_info:
        print()
        print("  Cross-model consistency (Spearman ρ):")
        for pair, info in consistency_info["pairwise_correlations"].items():
            print(f"    {pair:30s}  ρ={info['spearman_rho']}, p={info['p_value']}")

    print()
    print(f"  Output: {args.output}")
    print(f"  Report: {report_path}")
    print(f"  Embeddings: {args.embeddings_dir}/")
    print()


if __name__ == "__main__":
    main()
