#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════
#  LLM Creativity Study — Full Analysis Pipeline (Stages 4-8)
#  Run AFTER Stages 2-3 (coherence) are complete
# ═══════════════════════════════════════════════════════════════════════
#
#  Usage:
#    cd data/
#    bash ../scripts/run_analysis_pipeline.sh ../scripts auto
#
#  Arguments:
#    $1 = scripts directory (default: current dir)
#    $2 = device: auto|cuda|cpu (default: auto)
#
#  Expected inputs:
#    ./filtered/coherent.jsonl         (from Stage 3)
#    ./calibration_concepts_expanded.json
#
#  Outputs:
#    ./domain/domain_filtered.jsonl    (Stage 4)
#    ./domain/domain_report.json
#    ./with_lexical_structural.jsonl   (Stage 5)
#    ./embeddings/*/                   (Stage 6 — cached embeddings)
#    ./with_semantic.jsonl             (Stage 6)
#    ./results/final_report.json       (Stage 7)
#    ./results/cross_comparisons.json  (Stage 7)
#    ./results/posthoc_by_model.json   (Stage 8)
#    ./results/posthoc_by_prompt_type.json
#    ./results/posthoc_by_temperature.json
#
# ═══════════════════════════════════════════════════════════════════════

set -euo pipefail

SCRIPTS_DIR="${1:-.}"
DEVICE="${2:-auto}"

echo "═══════════════════════════════════════════════════════════"
echo "  LLM Creativity Study — Analysis Pipeline (Stages 4-8)"
echo "  Scripts: $SCRIPTS_DIR"
echo "  Device:  $DEVICE"
echo "═══════════════════════════════════════════════════════════"

# ─── Stage 4: Domain Relevance ──────────────────────────────────────
echo ""
echo "━━━ [Stage 4] Domain Relevance Analysis ━━━"
echo ""

python3 "$SCRIPTS_DIR/04_domain_relevance.py" \
    --input filtered/coherent.jsonl \
    --output-dir domain/ \
    --calibration calibration_concepts_expanded.json \
    --device "$DEVICE"

DOMAIN_COUNT=$(wc -l < domain/domain_filtered.jsonl)
echo "  → $DOMAIN_COUNT records passed domain filter"

# ─── Stage 5: Lexical & Structural ─────────────────────────────────
echo ""
echo "━━━ [Stage 5] Lexical & Structural Analysis ━━━"
echo ""

python3 "$SCRIPTS_DIR/05_lexical_structural.py" \
    --input domain/domain_filtered.jsonl \
    --output with_lexical_structural.jsonl \
    --calibration calibration_concepts_expanded.json

# ─── Stage 6: Semantic Position ─────────────────────────────────────
echo ""
echo "━━━ [Stage 6] Semantic Position Analysis ━━━"
echo "  Models: mpnet-2020, bge-2023, nomic-2024, gte-2024"
echo ""

python3 "$SCRIPTS_DIR/06_semantic_position.py" \
    --input with_lexical_structural.jsonl \
    --output with_semantic.jsonl \
    --calibration calibration_concepts_expanded.json \
    --embeddings-dir embeddings/ \
    --device "$DEVICE" \
    --batch-size 32

# ─── Stage 7: Aggregation & Report ─────────────────────────────────
echo ""
echo "━━━ [Stage 7] Aggregation & Final Report ━━━"
echo ""

python3 "$SCRIPTS_DIR/07_aggregate_report.py" \
    --input with_semantic.jsonl \
    --output-dir results/

# ─── Stage 8: Post-Hoc Tests ───────────────────────────────────────
echo ""
echo "━━━ [Stage 8] Post-Hoc Pairwise Comparisons ━━━"
echo ""

python3 "$SCRIPTS_DIR/08_posthoc_tests.py" \
    --input with_semantic.jsonl \
    --output-dir results/

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  PIPELINE COMPLETE"
echo ""
echo "  Key outputs:"
echo "    results/final_report.json"
echo "    results/cross_comparisons.json"
echo "    results/posthoc_by_model.json"
echo "    results/posthoc_by_prompt_type.json"
echo "    results/posthoc_by_temperature.json"
echo "    embeddings/semantic_report.json"
echo "    domain/domain_report.json"
echo ""
echo "  Full enriched data:"
echo "    with_semantic.jsonl (39 metrics per record)"
echo "═══════════════════════════════════════════════════════════"
