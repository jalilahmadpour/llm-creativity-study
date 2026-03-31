#!/usr/bin/env python3
"""
Stage 1: Data Loading & Validation
===================================
Validates raw generation data against the experiment config and research plan.
Produces a structured validation report identifying issues before analysis begins.

Usage:
    python 01_load_and_validate.py --data-dir /path/to/llm_creativity_v4
"""

import json
import sys
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import argparse
import hashlib

# ─── Configuration ───────────────────────────────────────────────────────────

EXPECTED_FIELDS = {
    "generation_id":   str,
    "timestamp":       str,
    "llm_model":       str,
    "provider":        str,
    "domain":          str,
    "prompt_type":     str,
    "prompt_text":     str,
    "raw_response":    str,
    "temperature":     (int, float, type(None)),
    "generation_index": int,
    "response_length": int,
    "success":         bool,
    "api_metadata":    dict,
}

REQUIRED_FILES = [
    "raw_generations_sample.jsonl",
    "raw_generations_stratified.jsonl",
    "calibration_concepts.json",
    "calibration_concepts_expanded.json",
    "experiment_config.json",
    "prompts.json",
    "generation_stats.json",
]


# ─── Helpers ─────────────────────────────────────────────────────────────────

class ValidationReport:
    """Collects findings across all validation checks."""

    def __init__(self):
        self.sections = []
        self.critical = []
        self.warnings = []
        self.info = []
        self.stats = {}

    def add_critical(self, msg):
        self.critical.append(msg)

    def add_warning(self, msg):
        self.warnings.append(msg)

    def add_info(self, msg):
        self.info.append(msg)

    def add_section(self, title, content):
        self.sections.append((title, content))

    def render(self):
        lines = []
        lines.append("=" * 72)
        lines.append("  DATA VALIDATION REPORT")
        lines.append(f"  Generated: {datetime.utcnow().isoformat()}Z")
        lines.append("=" * 72)

        # Summary counts
        lines.append("")
        lines.append(f"  CRITICAL ISSUES:  {len(self.critical)}")
        lines.append(f"  WARNINGS:         {len(self.warnings)}")
        lines.append(f"  INFO:             {len(self.info)}")
        lines.append("")

        if self.critical:
            lines.append("─" * 72)
            lines.append("  ❌  CRITICAL ISSUES (must fix before analysis)")
            lines.append("─" * 72)
            for i, msg in enumerate(self.critical, 1):
                lines.append(f"  C{i}. {msg}")
            lines.append("")

        if self.warnings:
            lines.append("─" * 72)
            lines.append("  ⚠️  WARNINGS (may affect results)")
            lines.append("─" * 72)
            for i, msg in enumerate(self.warnings, 1):
                lines.append(f"  W{i}. {msg}")
            lines.append("")

        if self.info:
            lines.append("─" * 72)
            lines.append("  ℹ️  INFORMATIONAL")
            lines.append("─" * 72)
            for i, msg in enumerate(self.info, 1):
                lines.append(f"  I{i}. {msg}")
            lines.append("")

        for title, content in self.sections:
            lines.append("─" * 72)
            lines.append(f"  {title}")
            lines.append("─" * 72)
            lines.append(content)
            lines.append("")

        lines.append("=" * 72)
        lines.append("  END OF VALIDATION REPORT")
        lines.append("=" * 72)
        return "\n".join(lines)


def load_jsonl(path):
    """Load a JSONL file, returning records and any parse errors."""
    records = []
    errors = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append((i, str(e)))
    return records, errors


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ─── Validation Checks ──────────────────────────────────────────────────────

def check_files_present(data_dir, report):
    """V1: Verify all required files exist."""
    missing = []
    present = []
    for fname in REQUIRED_FILES:
        p = data_dir / fname
        if p.exists():
            size_kb = p.stat().st_size / 1024
            present.append(f"{fname:45s}  {size_kb:>8.1f} KB")
        else:
            missing.append(fname)

    content = "\n".join(f"    ✓ {f}" for f in present)
    if missing:
        content += "\n" + "\n".join(f"    ✗ MISSING: {f}" for f in missing)
        report.add_critical(f"{len(missing)} required file(s) missing: {', '.join(missing)}")
    report.add_section("V1: FILE INVENTORY", content)


def check_jsonl_integrity(data_dir, report):
    """V2: Parse JSONL files and check for corruption."""
    results = {}
    for fname in ["raw_generations_sample.jsonl", "raw_generations_stratified.jsonl"]:
        path = data_dir / fname
        if not path.exists():
            continue
        records, errors = load_jsonl(path)
        results[fname] = (len(records), errors)
        if errors:
            report.add_critical(
                f"{fname}: {len(errors)} JSON parse error(s) (lines: "
                f"{', '.join(str(e[0]) for e in errors[:5])})"
            )

    content = "\n".join(
        f"    {fname}: {count} records, {len(errs)} parse errors"
        for fname, (count, errs) in results.items()
    )
    report.add_section("V2: JSONL INTEGRITY", content)
    return results


def check_schema(records, fname, report):
    """V3: Validate record schema against expected fields."""
    if not records:
        report.add_critical(f"{fname}: No records to validate schema")
        return

    missing_fields = Counter()
    type_errors = Counter()
    extra_fields = Counter()

    for i, rec in enumerate(records):
        for field, expected_type in EXPECTED_FIELDS.items():
            if field not in rec:
                missing_fields[field] += 1
            else:
                val = rec[field]
                if isinstance(expected_type, tuple):
                    if not isinstance(val, expected_type):
                        type_errors[field] += 1
                elif not isinstance(val, expected_type):
                    type_errors[field] += 1

        for key in rec:
            if key not in EXPECTED_FIELDS and key != "_condition_key":
                extra_fields[key] += 1

    lines = [f"    Checked {len(records)} records from {fname}"]
    if missing_fields:
        lines.append("    Missing fields:")
        for f, c in missing_fields.most_common():
            pct = c / len(records) * 100
            lines.append(f"      - {f}: missing in {c}/{len(records)} ({pct:.1f}%)")
            if pct > 50:
                report.add_critical(f"{fname}: Field '{f}' missing in {pct:.0f}% of records")
            elif pct > 0:
                report.add_warning(f"{fname}: Field '{f}' missing in {c} records ({pct:.1f}%)")
    else:
        lines.append("    All expected fields present in all records ✓")

    if type_errors:
        lines.append("    Type mismatches:")
        for f, c in type_errors.most_common():
            lines.append(f"      - {f}: wrong type in {c} records")
        report.add_warning(f"{fname}: Type mismatches in {sum(type_errors.values())} field(s)")

    if extra_fields:
        lines.append(f"    Extra fields: {', '.join(extra_fields.keys())}")

    report.add_section(f"V3: SCHEMA VALIDATION ({fname})", "\n".join(lines))


def check_design_coverage(records, config, stats, report):
    """V4: Check actual data against experimental design."""
    # Extract design parameters
    designed_models = list(config.get("models", {}).keys())
    designed_domains = config.get("domains", [])
    designed_prompts = config.get("prompt_types", [])
    designed_temps = config.get("temperatures", [])
    per_condition = config.get("generations_per_condition", 50)

    expected_total = (
        len(designed_models)
        * len(designed_domains)
        * len(designed_prompts)
        * len(designed_temps)
        * per_condition
    )

    # Actual data distributions
    actual_models = Counter(r.get("llm_model", "?") for r in records)
    actual_domains = Counter(r.get("domain", "?") for r in records)
    actual_prompts = Counter(r.get("prompt_type", "?") for r in records)
    actual_temps = Counter(str(r.get("temperature", "None")) for r in records)

    # Full dataset stats
    full_total = stats.get("counts", {}).get("total_records", "?")

    lines = []
    lines.append("    EXPERIMENTAL DESIGN vs ACTUAL DATA")
    lines.append("")
    lines.append(f"    Expected total (design):  {expected_total}")
    lines.append(f"    Full dataset (stats.json): {full_total}")
    lines.append(f"    Sample file records:       {len(records)}")
    lines.append("")

    # Models
    lines.append("    MODELS:")
    lines.append(f"      Designed ({len(designed_models)}): {', '.join(designed_models)}")
    lines.append(f"      In data  ({len(actual_models)}):  {', '.join(actual_models.keys())}")
    missing_models = set(designed_models) - set(actual_models.keys())
    if missing_models:
        report.add_critical(
            f"Missing {len(missing_models)} model(s) from sample data: "
            f"{', '.join(sorted(missing_models))}"
        )
        lines.append(f"      ❌ MISSING: {', '.join(sorted(missing_models))}")

    # Check full dataset model coverage from stats
    full_models = stats.get("counts", {}).get("by_model", {})
    if full_models:
        full_model_names = list(full_models.keys())
        if full_model_names == ["unknown"]:
            report.add_critical(
                f"Full dataset stats show all {full_total} records with model='unknown'. "
                f"Model field may not have been captured correctly in generation_stats.json, "
                f"but sample JSONL has llm_model='{list(actual_models.keys())[0]}'. "
                f"Stats script may use wrong field name."
            )
            lines.append(f"      ❌ Stats file shows model='unknown' for all records")

    lines.append("")

    # Temperatures
    lines.append("    TEMPERATURES:")
    lines.append(f"      Designed: {designed_temps}")
    lines.append(f"      In data:  {dict(actual_temps)}")
    if set(actual_temps.keys()) == {"None"} and designed_temps:
        report.add_critical(
            f"All temperatures are null/None in sample data. "
            f"Design calls for {designed_temps}. "
            f"Reasoning models (o4-mini) may not support temperature — "
            f"but other designed models (GPT-4.1, Claude) should."
        )
        lines.append(f"      ❌ ALL TEMPS NULL — multi-temp design not executed")

    lines.append("")

    # Domains
    lines.append("    DOMAINS:")
    for d in designed_domains:
        count = actual_domains.get(d, 0)
        marker = "✓" if count > 0 else "✗"
        lines.append(f"      {marker} {d}: {count}")
    missing_domains = set(designed_domains) - set(actual_domains.keys())
    if missing_domains:
        report.add_warning(f"Missing domain(s) in sample: {', '.join(missing_domains)}")

    lines.append("")

    # Prompt types
    lines.append("    PROMPT TYPES:")
    for p in designed_prompts:
        count = actual_prompts.get(p, 0)
        marker = "✓" if count > 0 else "✗"
        lines.append(f"      {marker} {p}: {count}")

    lines.append("")

    # Cross-tabulation
    lines.append("    CONDITION MATRIX (model × domain × prompt):")
    conditions = Counter()
    for r in records:
        key = (r.get("llm_model", "?"), r.get("domain", "?"), r.get("prompt_type", "?"))
        conditions[key] += 1

    for (m, d, p), count in sorted(conditions.items()):
        lines.append(f"      {m:30s} | {d:12s} | {p:25s} | n={count}")

    report.add_section("V4: DESIGN COVERAGE", "\n".join(lines))
    return {
        "missing_models": missing_models,
        "actual_models": actual_models,
        "actual_temps": actual_temps,
    }


def check_data_quality(records, fname, report):
    """V5: Check response quality metrics."""
    total = len(records)
    if total == 0:
        return

    # Success rate
    successes = sum(1 for r in records if r.get("success", False))
    failures = total - successes

    # Response lengths
    lengths = [r.get("response_length", 0) for r in records]
    empty = sum(1 for l in lengths if l == 0)
    short = sum(1 for l in lengths if 0 < l < 100)

    # Check for empty raw_response
    empty_text = sum(1 for r in records if not (r.get("raw_response") or "").strip())

    # Duplicate generation IDs
    ids = [r.get("generation_id", "") for r in records]
    dupes = len(ids) - len(set(ids))

    # Timestamp range
    timestamps = sorted(r.get("timestamp", "") for r in records if r.get("timestamp"))

    # API errors
    error_records = []
    for r in records:
        meta = r.get("api_metadata", {})
        errs = meta.get("errors", [])
        if errs:
            error_records.append(r.get("generation_id", "?"))
        attempts = meta.get("attempts", 1)
        if attempts > 1:
            error_records.append(f"{r.get('generation_id','?')} (retries={attempts})")

    lines = [f"    Quality check on {total} records from {fname}"]
    lines.append("")
    lines.append(f"    Success rate:     {successes}/{total} ({successes/total*100:.1f}%)")
    if failures > 0:
        report.add_warning(f"{fname}: {failures} failed generations ({failures/total*100:.1f}%)")
    lines.append(f"    Failed:           {failures}")
    lines.append(f"    Empty responses:  {empty_text}")
    lines.append(f"    Short (<100 ch):  {short}")
    lines.append(f"    Duplicate IDs:    {dupes}")
    if dupes > 0:
        report.add_critical(f"{fname}: {dupes} duplicate generation_id(s)")
    lines.append("")

    lines.append("    Response length distribution:")
    if lengths:
        sorted_lens = sorted(lengths)
        lines.append(f"      Min:    {sorted_lens[0]:>7,}")
        lines.append(f"      P25:    {sorted_lens[len(sorted_lens)//4]:>7,}")
        lines.append(f"      Median: {sorted_lens[len(sorted_lens)//2]:>7,}")
        lines.append(f"      P75:    {sorted_lens[3*len(sorted_lens)//4]:>7,}")
        lines.append(f"      Max:    {sorted_lens[-1]:>7,}")
        avg = sum(lengths) / len(lengths)
        lines.append(f"      Mean:   {avg:>7,.0f}")

    lines.append("")
    if timestamps:
        lines.append(f"    Timestamp range: {timestamps[0]} → {timestamps[-1]}")

    if error_records:
        lines.append(f"    Records with API errors/retries: {len(error_records)}")
    else:
        lines.append("    No API errors or retries detected ✓")

    report.add_section(f"V5: DATA QUALITY ({fname})", "\n".join(lines))


def check_calibration_data(data_dir, report):
    """V6: Validate calibration concept files."""
    lines = []

    for fname in ["calibration_concepts.json", "calibration_concepts_expanded.json"]:
        path = data_dir / fname
        if not path.exists():
            report.add_critical(f"Missing calibration file: {fname}")
            continue

        data = load_json(path)
        lines.append(f"    {fname}:")
        lines.append(f"      Top-level keys: {list(data.keys())}")

        for category in ["control_concepts", "known_concepts", "novel_concepts"]:
            if category not in data:
                report.add_warning(f"{fname}: Missing category '{category}'")
                continue
            cat_data = data[category]
            for domain, items in cat_data.items():
                count = len(items) if isinstance(items, list) else "?"
                lines.append(f"      {category}/{domain}: {count} items")

                # Check items have required fields
                if isinstance(items, list) and items:
                    sample = items[0]
                    has_name = "name" in sample
                    has_desc = "description" in sample
                    if not has_name or not has_desc:
                        report.add_warning(
                            f"{fname}/{category}/{domain}: "
                            f"Missing name={not has_name} description={not has_desc}"
                        )

        lines.append("")

    report.add_section("V6: CALIBRATION DATA", "\n".join(lines))


def check_design_feasibility(config, report):
    """V7: Assess whether the full experimental design is achievable."""
    models = config.get("models", {})
    domains = config.get("domains", [])
    prompts = config.get("prompt_types", [])
    temps = config.get("temperatures", [])
    per_cond = config.get("generations_per_condition", 50)

    n_conditions = len(models) * len(domains) * len(prompts) * len(temps)
    n_total = n_conditions * per_cond

    lines = []
    lines.append(f"    Models:      {len(models):>3}  {list(models.keys())}")
    lines.append(f"    Domains:     {len(domains):>3}  {domains}")
    lines.append(f"    Prompts:     {len(prompts):>3}  {prompts}")
    lines.append(f"    Temperatures:{len(temps):>3}  {temps}")
    lines.append(f"    Per condition:{per_cond:>3}")
    lines.append(f"    ─────────────────")
    lines.append(f"    Total conditions:    {n_conditions}")
    lines.append(f"    Total generations:   {n_total:,}")
    lines.append("")

    # Check for reasoning models that don't support temperature
    reasoning_models = [m for m, cfg in models.items() if cfg.get("type") == "reasoning"]
    if reasoning_models and temps:
        report.add_warning(
            f"Reasoning model(s) {reasoning_models} may not support temperature. "
            f"Design includes temps={temps}. These conditions may produce null temperatures."
        )
        lines.append(
            f"    ⚠️ Reasoning models {reasoning_models} may ignore temperature setting"
        )

    # Embedding models from config
    emb_models = config.get("embedding_models", [])
    lines.append(f"\n    Embedding models: {emb_models}")

    # Compare with research plan's 4-model recommendation
    if len(emb_models) < 4:
        report.add_warning(
            f"Config specifies {len(emb_models)} embedding model(s): {emb_models}. "
            f"Research plan recommends 4 models (mpnet-2020, bge-2023, nomic-2024, gte-2024) "
            f"for cross-model validation."
        )
        lines.append(
            f"    ⚠️ Research plan recommends 4 embedding models; config has {len(emb_models)}"
        )

    report.add_section("V7: DESIGN FEASIBILITY", "\n".join(lines))


def generate_recommendations(report, coverage_info):
    """Generate actionable recommendations based on findings."""
    lines = []

    if report.critical:
        lines.append("    PRIORITY 1 — Fix before any analysis:")
        lines.append("")

        if coverage_info.get("missing_models"):
            lines.append(
                "    1. COLLECT MISSING MODEL DATA: The sample contains only o4-mini.\n"
                "       The full experiment requires data from all 5 models.\n"
                "       Either the full dataset has them and the sample was drawn\n"
                "       incorrectly, or generation hasn't completed.\n"
                "       → Verify full raw_generations.jsonl for model coverage.\n"
                "       → If models are missing, re-run generation for those models."
            )

        all_null_temps = coverage_info.get("actual_temps", {})
        if set(all_null_temps.keys()) == {"None"}:
            lines.append(
                "\n    2. TEMPERATURE VARIATION: All records have temperature=null.\n"
                "       The design requires 3 temperature settings (0.7, 1.0, 1.3).\n"
                "       o4-mini (reasoning) may not honor temperature — this is expected.\n"
                "       → Verify other models were generated with varied temperatures.\n"
                "       → For o4-mini, document null temperature as inherent constraint."
            )

        lines.append(
            "\n    3. FIX STATS SCRIPT: generation_stats.json shows model='unknown'\n"
            "       for all records, but the JSONL uses 'llm_model' field.\n"
            "       → Update the stats script to read 'llm_model' instead of 'model'."
        )

    lines.append("\n    PRIORITY 2 — Enhance before publication:")
    lines.append(
        "\n    4. EXPAND EMBEDDING MODELS: Config lists 2 models; research plan\n"
        "       recommends 4 for cross-model validation.\n"
        "       → Add BAAI/bge-large-en-v1.5 and nomic-ai/nomic-embed-text-v1.5"
    )
    lines.append(
        "\n    5. CREATE STRATIFIED SAMPLE: Current sample is first-1000 (all o4-mini).\n"
        "       → Create a balanced sample with equal representation across\n"
        "          all models, domains, prompts, and temperatures for pipeline dev."
    )

    report.add_section("RECOMMENDATIONS", "\n".join(lines))


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Stage 1: Data Validation")
    parser.add_argument("--data-dir", type=str, default=".", help="Path to data directory")
    parser.add_argument("--output", type=str, default=None, help="Output report path")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    report = ValidationReport()

    print("Stage 1: Data Loading & Validation")
    print("=" * 50)

    # V1: File inventory
    print("  [1/7] Checking file inventory...")
    check_files_present(data_dir, report)

    # V2: JSONL integrity
    print("  [2/7] Parsing JSONL files...")
    jsonl_results = check_jsonl_integrity(data_dir, report)

    # Load records for deeper checks
    sample_records = []
    stratified_records = []
    sample_path = data_dir / "raw_generations_sample.jsonl"
    strat_path = data_dir / "raw_generations_stratified.jsonl"

    if sample_path.exists():
        sample_records, _ = load_jsonl(sample_path)
    if strat_path.exists():
        stratified_records, _ = load_jsonl(strat_path)

    # Use the larger set for analysis
    primary_records = sample_records if len(sample_records) >= len(stratified_records) else stratified_records
    primary_fname = "raw_generations_sample.jsonl" if primary_records is sample_records else "raw_generations_stratified.jsonl"

    # V3: Schema
    print("  [3/7] Validating schema...")
    check_schema(primary_records, primary_fname, report)

    # V4: Design coverage
    print("  [4/7] Checking design coverage...")
    config = load_json(data_dir / "experiment_config.json") if (data_dir / "experiment_config.json").exists() else {}
    stats = load_json(data_dir / "generation_stats.json") if (data_dir / "generation_stats.json").exists() else {}
    coverage_info = check_design_coverage(primary_records, config, stats, report)

    # V5: Data quality
    print("  [5/7] Assessing data quality...")
    check_data_quality(primary_records, primary_fname, report)

    # V6: Calibration data
    print("  [6/7] Validating calibration data...")
    check_calibration_data(data_dir, report)

    # V7: Design feasibility
    print("  [7/7] Assessing design feasibility...")
    check_design_feasibility(config, report)

    # Recommendations
    generate_recommendations(report, coverage_info)

    # Render and save
    report_text = report.render()
    print()
    print(report_text)

    out_path = args.output or str(data_dir / "validation_report.txt")
    with open(out_path, "w") as f:
        f.write(report_text)
    print(f"\nReport saved to: {out_path}")

    # Return exit code based on critical issues
    return 1 if report.critical else 0


if __name__ == "__main__":
    sys.exit(main())
