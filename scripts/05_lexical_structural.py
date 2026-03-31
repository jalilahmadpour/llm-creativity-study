#!/usr/bin/env python3
"""
Stage 5: Lexical Profile & Structural Properties
===================================================
Computes two characterization dimensions for each record:

DIMENSION 3 — Lexical Profile:
  - vocabulary_overlap: % of words shared with domain calibration corpus
  - oov_rate: out-of-vocabulary rate (words not in standard English dictionary)
  - technical_term_density: ratio of multi-syllable / rare words
  - type_token_ratio: lexical diversity (unique words / total words)
  - hapax_legomena_ratio: words appearing exactly once / total unique words

DIMENSION 4 — Structural Properties:
  - avg_sentence_length: mean words per sentence
  - max_sentence_length: longest sentence
  - sentence_count: total sentences
  - flesch_kincaid_grade: readability grade level
  - flesch_reading_ease: readability ease score
  - avg_word_length: mean characters per word
  - definition_structure_count: sentences matching "X is Y" / "X refers to" patterns
  - paragraph_count: structural organization

REQUIREMENTS:
    pip install nltk tqdm numpy
    python -c "import nltk; nltk.download('words'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng')"

USAGE:
    python 05_lexical_structural.py \
        --input domain/domain_filtered.jsonl \
        --output with_lexical_structural.jsonl \
        --calibration calibration_concepts.json
"""

import json
import os
import re
import math
import argparse
import logging
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─── Setup NLTK ─────────────────────────────────────────────────────────────

def setup_nltk():
    import nltk
    for resource in ["words", "punkt_tab", "averaged_perceptron_tagger_eng"]:
        try:
            nltk.data.find(f"corpora/{resource}" if resource == "words" else f"taggers/{resource}" if "tagger" in resource else f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


# ─── Sentence Splitting ────────────────────────────────────────────────────

def split_sentences(text: str) -> list:
    """Split text into sentences."""
    # Use regex-based splitter (faster than NLTK for bulk)
    raw = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    sentences = []
    for chunk in raw:
        for part in chunk.split('\n'):
            part = part.strip()
            if len(part) > 5:
                sentences.append(part)
    return sentences


def tokenize_words(text: str) -> list:
    """Simple word tokenizer — extracts alphabetic tokens."""
    return re.findall(r"[a-zA-Z]+(?:[-'][a-zA-Z]+)*", text.lower())


# ─── Lexical Profile ───────────────────────────────────────────────────────

class LexicalAnalyzer:
    """Compute lexical profile metrics."""

    def __init__(self, calibration_path=None):
        from nltk.corpus import words as nltk_words
        setup_nltk()

        self.english_words = set(w.lower() for w in nltk_words.words())
        log.info(f"English dictionary: {len(self.english_words)} words")

        # Build domain vocabularies from calibration concepts
        self.domain_vocabs = {}
        if calibration_path and os.path.exists(calibration_path):
            log.info(f"Loading calibration vocabulary from {calibration_path}")
            with open(calibration_path) as f:
                cal = json.load(f)

            # Structure: {metadata, control_concepts: {domain: [...]}, known_concepts, novel_concepts}
            concept_types = ["control_concepts", "known_concepts", "novel_concepts"]
            for ctype in concept_types:
                if ctype not in cal:
                    continue
                for domain, entries in cal[ctype].items():
                    if domain not in self.domain_vocabs:
                        self.domain_vocabs[domain] = set()
                    for entry in entries:
                        if isinstance(entry, dict):
                            desc = entry.get("description", "")
                            name = entry.get("name", "")
                        else:
                            desc = str(entry)
                            name = ""
                        self.domain_vocabs[domain].update(tokenize_words(desc))
                        self.domain_vocabs[domain].update(tokenize_words(name))

            for domain, vocab in self.domain_vocabs.items():
                log.info(f"  {domain}: {len(vocab)} vocabulary terms")

    def count_syllables(self, word: str) -> int:
        """Rough syllable count."""
        word = word.lower()
        count = 0
        vowels = "aeiouy"
        if word[0] in vowels:
            count += 1
        for i in range(1, len(word)):
            if word[i] in vowels and word[i-1] not in vowels:
                count += 1
        if word.endswith("e"):
            count -= 1
        return max(count, 1)

    def analyze(self, text: str, domain: str) -> dict:
        """Compute lexical profile for text."""
        words = tokenize_words(text)
        if not words:
            return {
                "word_count": 0, "unique_words": 0, "type_token_ratio": 0,
                "oov_rate": 0, "vocabulary_overlap": 0,
                "technical_term_density": 0, "hapax_legomena_ratio": 0,
                "avg_syllables": 0,
            }

        word_count = len(words)
        freq = Counter(words)
        unique_words = len(freq)

        # Type-token ratio (lexical diversity)
        ttr = unique_words / word_count

        # OOV rate
        oov = sum(1 for w in words if w not in self.english_words)
        oov_rate = oov / word_count

        # Vocabulary overlap with domain calibration corpus
        domain_vocab = self.domain_vocabs.get(domain, set())
        if domain_vocab:
            overlap = sum(1 for w in set(words) if w in domain_vocab)
            vocab_overlap = overlap / unique_words if unique_words > 0 else 0
        else:
            vocab_overlap = None  # No calibration data

        # Technical term density (multi-syllable words, 3+ syllables)
        polysyllabic = sum(1 for w in words if self.count_syllables(w) >= 3)
        tech_density = polysyllabic / word_count

        # Hapax legomena (words appearing exactly once)
        hapax = sum(1 for w, c in freq.items() if c == 1)
        hapax_ratio = hapax / unique_words if unique_words > 0 else 0

        # Average syllables per word
        avg_syl = sum(self.count_syllables(w) for w in words) / word_count

        return {
            "word_count": word_count,
            "unique_words": unique_words,
            "type_token_ratio": round(ttr, 4),
            "oov_rate": round(oov_rate, 4),
            "oov_count": oov,
            "vocabulary_overlap": round(vocab_overlap, 4) if vocab_overlap is not None else None,
            "technical_term_density": round(tech_density, 4),
            "hapax_legomena_ratio": round(hapax_ratio, 4),
            "hapax_count": hapax,
            "avg_syllables_per_word": round(avg_syl, 3),
            "polysyllabic_count": polysyllabic,
        }


# ─── Structural Properties ─────────────────────────────────────────────────

class StructuralAnalyzer:
    """Compute structural properties of text."""

    # Definition-like patterns
    DEFINITION_PATTERNS = [
        re.compile(r'\b\w+\s+(?:is|are|refers?\s+to|denotes?|describes?|represents?)\s+(?:a|an|the)\b', re.I),
        re.compile(r'\bdefin(?:e[ds]?|ition)\b', re.I),
        re.compile(r'\b(?:known|defined|understood)\s+as\b', re.I),
        re.compile(r'\bthe\s+concept\s+of\b', re.I),
        re.compile(r'\bwe\s+(?:define|propose|introduce|present)\b', re.I),
    ]

    def analyze(self, text: str) -> dict:
        """Compute structural properties."""
        sentences = split_sentences(text)
        words = tokenize_words(text)

        if not sentences or not words:
            return {
                "sentence_count": 0, "avg_sentence_length": 0,
                "max_sentence_length": 0, "min_sentence_length": 0,
                "std_sentence_length": 0,
                "flesch_kincaid_grade": 0, "flesch_reading_ease": 0,
                "avg_word_length": 0, "definition_structure_count": 0,
                "paragraph_count": 0,
            }

        # Sentence lengths
        sent_lengths = [len(tokenize_words(s)) for s in sentences]
        avg_sl = np.mean(sent_lengths)
        std_sl = np.std(sent_lengths) if len(sent_lengths) > 1 else 0

        # Word lengths
        word_lengths = [len(w) for w in words]
        avg_wl = np.mean(word_lengths)

        # Syllable count for readability
        total_syllables = sum(
            max(1, len(re.findall(r'[aeiouy]+', w.lower()))) for w in words
        )
        word_count = len(words)
        sent_count = len(sentences)

        # Flesch-Kincaid
        if sent_count > 0 and word_count > 0:
            fk_grade = (0.39 * (word_count / sent_count)
                       + 11.8 * (total_syllables / word_count)
                       - 15.59)
            fk_ease = (206.835
                      - 1.015 * (word_count / sent_count)
                      - 84.6 * (total_syllables / word_count))
        else:
            fk_grade = 0
            fk_ease = 0

        # Definition structures
        def_count = 0
        for sent in sentences:
            for pattern in self.DEFINITION_PATTERNS:
                if pattern.search(sent):
                    def_count += 1
                    break  # Count each sentence once

        # Paragraphs (double newline or significant whitespace)
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        if not paragraphs:
            paragraphs = [p.strip() for p in text.split('\n') if p.strip()]

        return {
            "sentence_count": sent_count,
            "avg_sentence_length": round(avg_sl, 2),
            "max_sentence_length": max(sent_lengths) if sent_lengths else 0,
            "min_sentence_length": min(sent_lengths) if sent_lengths else 0,
            "std_sentence_length": round(float(std_sl), 2),
            "flesch_kincaid_grade": round(fk_grade, 2),
            "flesch_reading_ease": round(fk_ease, 2),
            "avg_word_length": round(float(avg_wl), 2),
            "definition_structure_count": def_count,
            "definition_density": round(def_count / sent_count, 4) if sent_count > 0 else 0,
            "paragraph_count": len(paragraphs),
            "total_char_count": len(text),
        }


# ─── Main Pipeline ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Stage 5: Lexical & Structural Analysis")
    parser.add_argument("--input", required=True, help="Input JSONL")
    parser.add_argument("--output", required=True, help="Output JSONL")
    parser.add_argument("--calibration", default=None,
                        help="calibration_concepts.json for vocabulary overlap")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    # Load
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
    if args.resume and os.path.exists(args.output):
        with open(args.output) as f:
            for line in f:
                rec = json.loads(line.strip())
                processed_ids.add(rec.get("generation_id"))
        records = [r for r in records if r.get("generation_id") not in processed_ids]
        log.info(f"Resume: {len(processed_ids)} done, {len(records)} remaining")

    if not records:
        log.info("Nothing to process.")
        return

    # Initialize analyzers
    lexical = LexicalAnalyzer(calibration_path=args.calibration)
    structural = StructuralAnalyzer()

    # Process
    mode = "a" if args.resume else "w"
    with open(args.output, mode) as fout:
        for rec in tqdm(records, desc="Lexical + Structural"):
            text = rec.get("raw_response", "")
            domain = rec.get("domain", "unknown")

            try:
                lex = lexical.analyze(text, domain)
            except Exception as e:
                lex = {"error": str(e)}

            try:
                struct = structural.analyze(text)
            except Exception as e:
                struct = {"error": str(e)}

            rec["lexical_profile"] = lex
            rec["structural_properties"] = struct

            fout.write(json.dumps(rec) + "\n")

    log.info(f"Done. Output: {args.output}")

    # Quick summary stats
    log.info("Computing summary...")
    ttrs = []
    oovs = []
    fk_grades = []
    avg_sls = []

    with open(args.output) as f:
        for line in f:
            rec = json.loads(line.strip())
            lex = rec.get("lexical_profile", {})
            struct = rec.get("structural_properties", {})
            if "error" not in lex:
                ttrs.append(lex.get("type_token_ratio", 0))
                oovs.append(lex.get("oov_rate", 0))
            if "error" not in struct:
                fk_grades.append(struct.get("flesch_kincaid_grade", 0))
                avg_sls.append(struct.get("avg_sentence_length", 0))

    def pct(vals, p):
        s = sorted(vals)
        return round(s[int(len(s) * p / 100)], 3) if s else 0

    print()
    print("=" * 60)
    print("  LEXICAL & STRUCTURAL SUMMARY")
    print("=" * 60)
    if ttrs:
        print(f"  Type-Token Ratio:     median={pct(ttrs,50)}, p5={pct(ttrs,5)}, p95={pct(ttrs,95)}")
    if oovs:
        print(f"  OOV Rate:             median={pct(oovs,50)}, p5={pct(oovs,5)}, p95={pct(oovs,95)}")
    if fk_grades:
        print(f"  Flesch-Kincaid Grade: median={pct(fk_grades,50)}, p5={pct(fk_grades,5)}, p95={pct(fk_grades,95)}")
    if avg_sls:
        print(f"  Avg Sentence Length:  median={pct(avg_sls,50)}, p5={pct(avg_sls,5)}, p95={pct(avg_sls,95)}")
    print()


if __name__ == "__main__":
    main()
