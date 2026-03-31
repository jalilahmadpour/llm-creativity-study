#!/usr/bin/env python3
"""
Stage 4: Domain Relevance Analysis
=====================================
For each coherent record, computes:
  1. Domain keyword density (curated domain-specific terms)
  2. Zero-shot domain classifier confidence (using sentence-transformers + NLI)
  3. Domain relevance flag (pass/fail)

Outputs:
  - with_domain.jsonl — all records with domain metrics appended
  - domain_filtered.jsonl — records passing domain relevance filter
  - domain_report.json — filtering statistics

REQUIREMENTS:
    pip install sentence-transformers torch tqdm numpy

USAGE:
    python 04_domain_relevance.py \
        --input filtered/coherent.jsonl \
        --output-dir domain/ \
        --calibration calibration_concepts.json \
        --device auto
"""

import json
import os
import re
import argparse
import logging
from collections import defaultdict, Counter
from datetime import datetime

import numpy as np
import torch
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─── Domain Keyword Sets ────────────────────────────────────────────────────
# Curated high-precision terms. A text mentioning several of these is almost
# certainly about the target domain.

DOMAIN_KEYWORDS = {
    "physics": {
        "core": {"quantum", "relativity", "entropy", "photon", "boson", "fermion",
                 "gravitational", "electromagnetic", "thermodynamic", "wavelength",
                 "momentum", "velocity", "acceleration", "kinetic", "potential energy",
                 "field theory", "spacetime", "particle", "nucleus", "electron",
                 "proton", "neutron", "quark", "lepton", "gauge", "hamiltonian",
                 "lagrangian", "wave function", "superposition", "entanglement",
                 "decoherence", "planck", "schwarzschild", "lorentz"},
        "broader": {"force", "energy", "mass", "charge", "spin", "frequency",
                    "amplitude", "oscillation", "resonance", "diffraction",
                    "interference", "spectrum", "radiation", "magnetic",
                    "electric", "tensor", "symmetry", "conservation"}
    },
    "biology": {
        "core": {"gene", "protein", "enzyme", "cell", "dna", "rna", "ribosome",
                 "mitochondria", "chromosome", "genome", "phenotype", "genotype",
                 "mutation", "transcription", "translation", "metabolic",
                 "photosynthesis", "organelle", "cytoplasm", "membrane",
                 "receptor", "ligand", "neural", "synapse", "axon",
                 "homeostasis", "apoptosis", "mitosis", "meiosis", "allele",
                 "epigenetic", "phylogenetic", "ecosystem", "biodiversity"},
        "broader": {"species", "organism", "tissue", "organ", "evolution",
                    "natural selection", "adaptation", "population", "ecology",
                    "molecular", "cellular", "biological", "physiological",
                    "anatomical", "pathogen", "immune", "hormone"}
    },
    "mathematics": {
        "core": {"theorem", "proof", "lemma", "conjecture", "axiom", "corollary",
                 "topological", "algebraic", "manifold", "homomorphism",
                 "isomorphism", "eigenvalue", "eigenvector", "determinant",
                 "polynomial", "differential equation", "integral", "derivative",
                 "convergence", "continuity", "bijection", "surjection",
                 "injective", "cardinality", "countable", "compact",
                 "hilbert space", "banach", "metric space", "group theory",
                 "ring", "field", "vector space", "linear transformation"},
        "broader": {"equation", "function", "variable", "matrix", "dimension",
                    "set", "sequence", "series", "limit", "infinity",
                    "probability", "distribution", "stochastic", "combinatorial",
                    "geometric", "analytic", "numerical", "optimization"}
    },
    "philosophy": {
        "core": {"epistemological", "ontological", "metaphysical", "phenomenological",
                 "hermeneutic", "dialectic", "teleological", "deontological",
                 "consequentialism", "utilitarianism", "existentialism",
                 "empiricism", "rationalism", "pragmatism", "dualism",
                 "monism", "solipsism", "determinism", "compatibilism",
                 "qualia", "consciousness", "intentionality", "a priori",
                 "a posteriori", "categorical imperative", "virtue ethics",
                 "moral realism", "nominalism", "platonism", "transcendental"},
        "broader": {"ethics", "morality", "knowledge", "truth", "reality",
                    "existence", "consciousness", "mind", "reason", "logic",
                    "argument", "premise", "conclusion", "validity",
                    "epistemology", "ontology", "metaphysics", "aesthetic"}
    },
    "economics": {
        "core": {"marginal utility", "equilibrium", "elasticity", "gdp",
                 "inflation", "deflation", "monetary policy", "fiscal policy",
                 "supply and demand", "market failure", "externality",
                 "oligopoly", "monopoly", "pareto", "nash equilibrium",
                 "game theory", "utility function", "indifference curve",
                 "comparative advantage", "opportunity cost", "deadweight loss",
                 "moral hazard", "adverse selection", "keynesian",
                 "neoclassical", "macroeconomic", "microeconomic"},
        "broader": {"market", "price", "cost", "profit", "revenue", "trade",
                    "investment", "capital", "labor", "wage", "interest rate",
                    "tax", "subsidy", "regulation", "competition",
                    "productivity", "growth", "recession", "unemployment"}
    }
}


def compute_keyword_density(text: str, domain: str) -> dict:
    """Compute domain keyword density for text."""
    text_lower = text.lower()
    words = text_lower.split()
    word_count = len(words)

    if word_count == 0:
        return {"core_hits": 0, "broader_hits": 0, "core_density": 0.0,
                "broader_density": 0.0, "total_density": 0.0, "matched_terms": []}

    domain_kw = DOMAIN_KEYWORDS.get(domain, {"core": set(), "broader": set()})
    core_hits = []
    broader_hits = []

    for term in domain_kw["core"]:
        if term in text_lower:
            core_hits.append(term)
    for term in domain_kw["broader"]:
        if term in text_lower:
            broader_hits.append(term)

    core_count = len(core_hits)
    broader_count = len(broader_hits)

    return {
        "core_hits": core_count,
        "broader_hits": broader_count,
        "core_density": round(core_count / word_count * 100, 3),
        "broader_density": round(broader_count / word_count * 100, 3),
        "total_density": round((core_count + broader_count) / word_count * 100, 3),
        "matched_core_terms": core_hits[:10],  # Cap for storage
        "matched_broader_terms": broader_hits[:10],
    }


def compute_cross_domain_scores(text: str, target_domain: str) -> dict:
    """Check if text matches other domains better than its target."""
    text_lower = text.lower()
    scores = {}
    for domain, kw in DOMAIN_KEYWORDS.items():
        hits = sum(1 for t in kw["core"] if t in text_lower)
        hits += sum(0.5 for t in kw["broader"] if t in text_lower)
        scores[domain] = round(hits, 1)

    target_score = scores.get(target_domain, 0)
    best_domain = max(scores, key=scores.get)
    best_score = scores[best_domain]

    return {
        "domain_scores": scores,
        "target_score": target_score,
        "best_matching_domain": best_domain,
        "best_matching_score": best_score,
        "target_is_best": best_domain == target_domain,
        "score_ratio": round(target_score / best_score, 3) if best_score > 0 else 1.0,
    }


class ZeroShotDomainClassifier:
    """Use a cross-encoder NLI model for zero-shot domain classification."""

    def __init__(self, device="cpu"):
        from sentence_transformers import CrossEncoder
        log.info("Loading zero-shot classifier (cross-encoder/nli-deberta-v3-base)...")
        self.model = CrossEncoder("cross-encoder/nli-deberta-v3-base", device=device)
        self.domain_hypotheses = {
            "physics": "This text is about physics or physical science.",
            "biology": "This text is about biology or life science.",
            "mathematics": "This text is about mathematics or mathematical theory.",
            "philosophy": "This text is about philosophy or philosophical ideas.",
            "economics": "This text is about economics or economic theory.",
        }

    def classify(self, text: str, target_domain: str) -> dict:
        """Return classification scores for all domains."""
        if not text or not text.strip():
            return {"classifier_scores": {}, "classifier_target_score": 0.0,
                    "classifier_best_domain": "unknown"}

        # Truncate to ~512 tokens worth of text
        truncated = " ".join(text.split()[:400])

        pairs = [(truncated, hyp) for hyp in self.domain_hypotheses.values()]
        # CrossEncoder returns [contradiction, neutral, entailment] scores
        raw_scores = self.model.predict(pairs)

        scores = {}
        for i, domain in enumerate(self.domain_hypotheses):
            # Use entailment score (index 2) as confidence
            entailment = float(raw_scores[i][2]) if len(raw_scores[i]) > 2 else float(raw_scores[i][-1])
            scores[domain] = round(entailment, 4)

        target_score = scores.get(target_domain, 0.0)
        best_domain = max(scores, key=scores.get)

        return {
            "classifier_scores": scores,
            "classifier_target_score": target_score,
            "classifier_best_domain": best_domain,
            "classifier_target_is_best": best_domain == target_domain,
        }


def main():
    parser = argparse.ArgumentParser(description="Stage 4: Domain Relevance")
    parser.add_argument("--input", required=True, help="Input JSONL (coherent records)")
    parser.add_argument("--output-dir", default="domain", help="Output directory")
    parser.add_argument("--calibration", default=None,
                        help="Calibration concepts JSON (for reference keyword baseline)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-classifier", action="store_true",
                        help="Skip zero-shot classifier (faster, keyword-only)")
    parser.add_argument("--keyword-threshold", type=float, default=0.5,
                        help="Min total keyword density to pass (default: 0.5)")
    parser.add_argument("--classifier-threshold", type=float, default=0.3,
                        help="Min classifier entailment score (default: 0.3)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    log.info(f"Device: {device}")

    # Load records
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

    # Resume
    processed_ids = set()
    output_path = os.path.join(args.output_dir, "with_domain.jsonl")
    if args.resume and os.path.exists(output_path):
        with open(output_path) as f:
            for line in f:
                rec = json.loads(line.strip())
                processed_ids.add(rec.get("generation_id"))
        records = [r for r in records if r.get("generation_id") not in processed_ids]
        log.info(f"Resume: {len(processed_ids)} done, {len(records)} remaining")

    # Initialize classifier
    classifier = None
    if not args.skip_classifier:
        try:
            classifier = ZeroShotDomainClassifier(device=device)
        except Exception as e:
            log.warning(f"Classifier failed to load: {e}. Continuing with keywords only.")

    # Process
    mode = "a" if args.resume else "w"
    passed = 0
    failed = 0
    by_model = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0})
    by_domain = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0})

    with open(output_path, mode) as fout:
        for rec in tqdm(records, desc="Domain relevance"):
            text = rec.get("raw_response", "")
            domain = rec.get("domain", "unknown")
            model = rec.get("llm_model", "unknown")

            domain_info = {
                "domain_analysis_timestamp": datetime.now().isoformat(),
            }

            # Keyword density
            kw = compute_keyword_density(text, domain)
            domain_info["keywords"] = kw

            # Cross-domain comparison
            cross = compute_cross_domain_scores(text, domain)
            domain_info["cross_domain"] = cross

            # Zero-shot classifier
            if classifier:
                try:
                    cls = classifier.classify(text, domain)
                    domain_info["classifier"] = cls
                except Exception as e:
                    domain_info["classifier"] = {"error": str(e)}
                    cls = {}
            else:
                cls = {}

            # Filtering decision
            kw_pass = kw["total_density"] >= args.keyword_threshold or kw["core_hits"] >= 2
            cls_pass = cls.get("classifier_target_score", 1.0) >= args.classifier_threshold

            # Pass if EITHER keyword OR classifier says domain-relevant
            # (lenient: only fail if both methods reject)
            domain_pass = kw_pass or cls_pass

            domain_info["filter"] = {
                "keyword_pass": kw_pass,
                "classifier_pass": cls_pass,
                "domain_relevant": domain_pass,
            }

            rec["domain_analysis"] = domain_info

            fout.write(json.dumps(rec) + "\n")
            fout.flush()

            by_model[model]["total"] += 1
            by_domain[domain]["total"] += 1
            if domain_pass:
                passed += 1
                by_model[model]["passed"] += 1
                by_domain[domain]["passed"] += 1
            else:
                failed += 1
                by_model[model]["failed"] += 1
                by_domain[domain]["failed"] += 1

    # Write filtered output
    filtered_path = os.path.join(args.output_dir, "domain_filtered.jsonl")
    filtered_count = 0
    with open(output_path) as fin, open(filtered_path, "w") as fout:
        for line in fin:
            rec = json.loads(line.strip())
            if rec.get("domain_analysis", {}).get("filter", {}).get("domain_relevant", False):
                fout.write(json.dumps(rec) + "\n")
                filtered_count += 1

    # Report
    total = passed + failed
    report = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "thresholds": {
                "keyword_density_min": args.keyword_threshold,
                "classifier_entailment_min": args.classifier_threshold,
                "rule": "pass if keyword_pass OR classifier_pass",
            },
            "classifier_used": classifier is not None,
        },
        "overview": {
            "total_records": total,
            "domain_relevant": passed,
            "not_domain_relevant": failed,
            "relevance_rate": round(passed / total * 100, 1) if total > 0 else 0,
        },
        "by_model": {k: dict(v) for k, v in by_model.items()},
        "by_domain": {k: dict(v) for k, v in by_domain.items()},
    }

    report_path = os.path.join(args.output_dir, "domain_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Print summary
    print()
    print("=" * 60)
    print("  DOMAIN RELEVANCE RESULTS")
    print("=" * 60)
    print(f"  Total:            {total:>6,}")
    print(f"  Domain relevant:  {passed:>6,}  ({report['overview']['relevance_rate']}%)")
    print(f"  Off-domain:       {failed:>6,}")
    print()
    print("  By domain:")
    for d, info in sorted(by_domain.items()):
        rate = round(info["passed"] / info["total"] * 100, 1) if info["total"] > 0 else 0
        print(f"    {d:20s}  {info['passed']:>5,}/{info['total']:>5,}  ({rate}%)")
    print()
    print(f"  Output: {filtered_path} ({filtered_count} records)")
    print()


if __name__ == "__main__":
    main()
