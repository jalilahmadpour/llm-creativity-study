#!/usr/bin/env python3
"""
Stage 2: Compute Coherence Metrics
====================================
Computes three coherence dimensions for each generation:
  1. Perplexity (GPT-2 based) — lower = more coherent
  2. Grammar errors per 100 words (LanguageTool) — lower = more grammatical
  3. Semantic consistency (sentence embedding similarity) — higher = more consistent

Outputs: JSONL file with original records + coherence metrics appended.

REQUIREMENTS:
    pip install torch transformers sentence-transformers language-tool-python tqdm

USAGE:
    python 02_compute_coherence.py \
        --input raw_generations.jsonl \
        --output with_coherence.jsonl \
        --batch-size 8 \
        --device cuda  # or cpu

    # Resume after interruption (skips already-processed IDs):
    python 02_compute_coherence.py \
        --input raw_generations.jsonl \
        --output with_coherence.jsonl \
        --resume

RUNTIME ESTIMATE:
    ~6,770 records × ~0.5s each ≈ 55 minutes on GPU, ~3-4 hours on CPU

Author: Analysis pipeline for LLM Creativity Study V4
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import os
import re
import sys
import math
import argparse
import logging
from datetime import datetime
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

# ─── Logging ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Perplexity (GPT-2) ─────────────────────────────────────────────────────

class PerplexityScorer:
    """Compute pseudo-perplexity using GPT-2."""

    def __init__(self, model_name="gpt2", device="cpu", max_length=1024):
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast

        log.info(f"Loading perplexity model: {model_name} on {device}")
        self.device = torch.device(device)
        self.tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.max_length = max_length

    @torch.no_grad()
    def score(self, text: str) -> float:
        """Return perplexity of text. Lower = more coherent."""
        if not text or not text.strip():
            return float("inf")

        # Truncate to max_length tokens
        encodings = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=self.max_length
        )
        input_ids = encodings.input_ids.to(self.device)

        if input_ids.shape[1] < 2:
            return float("inf")

        # Compute loss
        outputs = self.model(input_ids, labels=input_ids)
        loss = outputs.loss.item()
        perplexity = math.exp(loss)

        return round(perplexity, 2)


# ─── Grammar Errors (LanguageTool) ───────────────────────────────────────────

class GrammarScorer:
    """Count grammar errors using LanguageTool."""

    def __init__(self):
        import language_tool_python

        log.info("Loading LanguageTool (first run downloads ~200MB)...")
        self.tool = language_tool_python.LanguageTool("en-US")

        # Categories to ignore (stylistic, not grammatical)
        self.ignore_categories = {
            "REDUNDANCY", "STYLE", "TYPOGRAPHY", "CASING",
            "COLLOQUIALISMS", "GENDER_NEUTRALITY",
        }
        # Rules to ignore (common false positives in scientific text)
        self.ignore_rules = {
            "MORFOLOGIK_RULE_EN_US",  # Unknown words (scientific terms)
            "UPPERCASE_SENTENCE_START",  # Bullet points
            "EN_QUOTES",  # Quote style
            "COMMA_PARENTHESIS_WHITESPACE",
            "DASH_RULE",
        }

    def score(self, text: str) -> dict:
        """Return grammar error count and rate per 100 words."""
        if not text or not text.strip():
            return {"grammar_errors": 0, "grammar_errors_per_100w": 0.0, "word_count": 0}

        # Clean text: remove markdown-style formatting, bullets, special chars
        clean = re.sub(r'[•–—]', ' ', text)
        clean = re.sub(r'\s+', ' ', clean).strip()

        matches = self.tool.check(clean)

        # Filter to real grammar issues
        real_errors = [
            m for m in matches
            if m.category not in self.ignore_categories
            and m.ruleId not in self.ignore_rules
        ]

        word_count = len(clean.split())
        rate = (len(real_errors) / word_count * 100) if word_count > 0 else 0.0

        return {
            "grammar_errors": len(real_errors),
            "grammar_errors_per_100w": round(rate, 2),
            "word_count": word_count,
            "grammar_errors_raw": len(matches),  # Before filtering
        }


# ─── Semantic Consistency (Sentence Embeddings) ─────────────────────────────

class SemanticConsistencyScorer:
    """Measure internal semantic consistency via pairwise sentence similarity."""

    def __init__(self, model_name="all-MiniLM-L6-v2", device="cpu"):
        from sentence_transformers import SentenceTransformer

        log.info(f"Loading sentence model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)

    def _split_sentences(self, text: str) -> list:
        """Simple sentence splitter (handles abbreviations reasonably)."""
        # Split on period/question/exclamation followed by space+uppercase or newline
        raw = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        # Also split on newlines that look like separate thoughts
        sentences = []
        for chunk in raw:
            parts = chunk.split('\n')
            for p in parts:
                p = p.strip()
                if len(p) > 20:  # Skip very short fragments
                    sentences.append(p)
        return sentences

    def score(self, text: str) -> dict:
        """Return average pairwise cosine similarity of sentences."""
        if not text or not text.strip():
            return {"semantic_consistency": 0.0, "n_sentences": 0}

        sentences = self._split_sentences(text)

        if len(sentences) < 2:
            return {"semantic_consistency": 1.0, "n_sentences": len(sentences)}

        # Cap at 30 sentences to limit compute
        if len(sentences) > 30:
            # Sample evenly
            indices = np.linspace(0, len(sentences) - 1, 30, dtype=int)
            sentences = [sentences[i] for i in indices]

        embeddings = self.model.encode(sentences, show_progress_bar=False)

        # Compute pairwise cosine similarities
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # avoid division by zero
        normed = embeddings / norms

        # Pairwise similarity matrix
        sim_matrix = normed @ normed.T
        n = len(sentences)

        # Average of upper triangle (excluding diagonal)
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        avg_sim = float(sim_matrix[mask].mean())

        return {
            "semantic_consistency": round(avg_sim, 4),
            "n_sentences": len(sentences),
        }


# ─── Main Pipeline ───────────────────────────────────────────────────────────

def load_processed_ids(output_path: str) -> set:
    """Load IDs already processed (for resume support)."""
    ids = set()
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    ids.add(rec.get("generation_id", ""))
                except json.JSONDecodeError:
                    continue
    return ids


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Compute Coherence Metrics")
    parser.add_argument("--input", required=True, help="Input JSONL (raw generations)")
    parser.add_argument("--output", required=True, help="Output JSONL (with coherence)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (for future use)")
    parser.add_argument("--device", default="auto", help="cpu, cuda, mps, or auto")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output")
    parser.add_argument("--skip-grammar", action="store_true",
                        help="Skip grammar checking (slow, requires Java)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N records (for testing)")
    args = parser.parse_args()

    # Device selection
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    log.info(f"Using device: {device}")

    # Load input records
    log.info(f"Loading input: {args.input}")
    records = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    log.info(f"Loaded {len(records)} records")

    if args.limit:
        records = records[:args.limit]
        log.info(f"Limited to first {args.limit} records")

    # Resume support
    processed_ids = set()
    if args.resume:
        processed_ids = load_processed_ids(args.output)
        log.info(f"Resume mode: {len(processed_ids)} already processed")
        records = [r for r in records if r.get("generation_id") not in processed_ids]
        log.info(f"Remaining: {len(records)} records")

    if not records:
        log.info("Nothing to process. Done.")
        return

    # Initialize scorers
    log.info("Initializing scorers...")
    ppl_scorer = PerplexityScorer(device=device)
    sem_scorer = SemanticConsistencyScorer(device=device)

    grammar_scorer = None
    if not args.skip_grammar:
        try:
            grammar_scorer = GrammarScorer()
        except Exception as e:
            log.warning(f"LanguageTool failed to load: {e}")
            log.warning("Continuing without grammar checking. Use --skip-grammar to suppress.")
            grammar_scorer = None

    # Process records
    log.info(f"Processing {len(records)} records...")
    mode = "a" if args.resume else "w"

    stats = {
        "processed": 0,
        "failed_ppl": 0,
        "failed_grammar": 0,
        "failed_semantic": 0,
    }

    with open(args.output, mode) as fout:
        for rec in tqdm(records, desc="Computing coherence"):
            text = (rec.get("raw_response") or "").strip()
            gen_id = rec.get("generation_id", "unknown")
            success = rec.get("success", True)

            coherence = {
                "coherence_computed": True,
                "coherence_timestamp": datetime.now().isoformat(),
            }

            # Skip failed generations
            if not success or not text:
                coherence.update({
                    "perplexity": None,
                    "grammar_errors": None,
                    "grammar_errors_per_100w": None,
                    "word_count": 0,
                    "semantic_consistency": None,
                    "n_sentences": 0,
                    "coherence_computed": False,
                    "coherence_skip_reason": "empty_or_failed",
                })
                rec["coherence"] = coherence
                fout.write(json.dumps(rec) + "\n")
                stats["processed"] += 1
                continue

            # 1. Perplexity
            try:
                ppl = ppl_scorer.score(text)
                coherence["perplexity"] = ppl
            except Exception as e:
                coherence["perplexity"] = None
                coherence["perplexity_error"] = str(e)
                stats["failed_ppl"] += 1

            # 2. Grammar
            if grammar_scorer:
                try:
                    gram = grammar_scorer.score(text)
                    coherence.update(gram)
                except Exception as e:
                    coherence["grammar_errors"] = None
                    coherence["grammar_errors_per_100w"] = None
                    coherence["grammar_error_msg"] = str(e)
                    stats["failed_grammar"] += 1
            else:
                coherence["grammar_errors"] = None
                coherence["grammar_errors_per_100w"] = None
                coherence["grammar_skipped"] = True

            # 3. Semantic consistency
            try:
                sem = sem_scorer.score(text)
                coherence.update(sem)
            except Exception as e:
                coherence["semantic_consistency"] = None
                coherence["semantic_error"] = str(e)
                stats["failed_semantic"] += 1

            rec["coherence"] = coherence
            fout.write(json.dumps(rec) + "\n")
            fout.flush()  # Flush for resume safety
            stats["processed"] += 1

    # Summary
    log.info("=" * 60)
    log.info("COHERENCE COMPUTATION COMPLETE")
    log.info(f"  Processed:       {stats['processed']}")
    log.info(f"  PPL failures:    {stats['failed_ppl']}")
    log.info(f"  Grammar failures:{stats['failed_grammar']}")
    log.info(f"  Semantic failures:{stats['failed_semantic']}")
    log.info(f"  Output: {args.output}")
    log.info("=" * 60)

    # Also write a quick stats summary
    stats_path = args.output.replace(".jsonl", "_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    log.info(f"  Stats: {stats_path}")


if __name__ == "__main__":
    main()
