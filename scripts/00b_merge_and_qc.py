#!/usr/bin/env python3
"""
Stage 0b: Merge & QC for new generations (revision addition)
=============================================================
Validates new model generations (GPT-5.5 and/or open-source) BEFORE merging
into the master raw_generations.jsonl, then optionally merges.

Checks: (1) cell counts, (2) success rate, (3) reasoning-trace leakage,
(4) truncation proxy, (5) 13-field schema.

USAGE
    # QC only:
    python 00b_merge_and_qc.py --new data/raw_generations_gpt55.jsonl
    # QC several:
    python 00b_merge_and_qc.py --new data/raw_generations_gpt55.jsonl data/raw_generations_oss.jsonl
    # QC then APPEND to master (after reviewing the report):
    python 00b_merge_and_qc.py --new f1.jsonl f2.jsonl --master data/raw_generations.jsonl --merge
"""
import json, argparse, sys, logging
from collections import defaultdict, Counter

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

REQUIRED_FIELDS = {
    "generation_id": str, "timestamp": str, "llm_model": str, "provider": str,
    "domain": str, "prompt_type": str, "prompt_text": str,
    "raw_response": (str, type(None)), "temperature": (int, float, type(None)),
    "generation_index": int,
    "response_length": int, "success": bool, "api_metadata": dict,
}
LEAK_MARKERS = ["<think>", "</think>", "let me think", "let's think",
                "first, i need to", "step 1:", "step 1.", "reasoning:",
                "chain of thought", "i should consider", "okay, the user",
                "the user wants", "let me start by"]


def load(path):
    rows = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                log.error(f"  [{path}:{ln}] JSON parse error: {e}")
    return rows


def qc_file(path, expected_per_cell, trunc_threshold):
    rows = load(path)
    log.info(f"\n{'='*64}\nFILE: {path}\n{'='*64}")
    log.info(f"Total records: {len(rows)}")
    if not rows:
        return False
    log.info(f"Models present: {dict(Counter(r.get('llm_model','?') for r in rows))}")
    ok = True

    schema_errs = 0
    for r in rows:
        bad = False
        for field, typ in REQUIRED_FIELDS.items():
            if field not in r or not isinstance(r[field], typ):
                bad = True; break
        if bad:
            schema_errs += 1
    if schema_errs:
        log.info(f"[SCHEMA]   FAIL - {schema_errs} records with missing/mistyped fields"); ok = False
    else:
        log.info(f"[SCHEMA]   PASS - all {len(rows)} records have the 13 fields")

    cells = defaultdict(int)
    for r in rows:
        cells[(r.get("domain"), r.get("prompt_type"), r.get("temperature"))] += 1
    bad_cells = {k: v for k, v in cells.items() if v != expected_per_cell}
    log.info(f"[CELLS]    {len(cells)} cells; expected {expected_per_cell}/cell")
    if bad_cells:
        log.info(f"[CELLS]    FAIL - {len(bad_cells)} cells off target:")
        for k, v in sorted(bad_cells.items(), key=lambda x: str(x[0]))[:20]:
            log.info(f"             {k}: {v}")
        ok = False
    else:
        log.info(f"[CELLS]    PASS - every cell has exactly {expected_per_cell}")

    n_ok = sum(1 for r in rows if r.get("success"))
    rate = 100.0 * n_ok / len(rows)
    log.info(f"[SUCCESS]  {n_ok}/{len(rows)} ({rate:.1f}%)")
    if rate < 97.0:
        log.info("[SUCCESS]  WARN - below 97%; re-run failed IDs"); ok = False

    flagged = [r["generation_id"] for r in rows
               if r.get("raw_response") and any(m in r["raw_response"].lower() for m in LEAK_MARKERS)]
    if flagged:
        log.info(f"[LEAKAGE]  WARN - {len(flagged)} responses contain CoT-like markers")
        for gid in flagged[:8]:
            log.info(f"             {gid}")
        log.info("           -> MANUALLY inspect; reasoning traces must not be in raw_response")
        ok = False
    else:
        log.info("[LEAKAGE]  PASS - no chain-of-thought markers detected")

    truncated = [r["generation_id"] for r in rows
                 if (r.get("api_metadata", {}) or {}).get("finish_reason") in ("length", "max_tokens")]
    succ = [r for r in rows if r.get("success")]
    lengths = [r.get("response_length", 0) for r in succ]
    med = sorted(lengths)[len(lengths) // 2] if lengths else 0
    log.info(f"[TRUNC]    median chars (success) = {med}; "
             f"{len(truncated)} records truncated (finish_reason length/max_tokens)")
    if truncated:
        for gid in truncated[:8]:
            log.info(f"             {gid}")
        log.info("           -> token cap cut these short; raise --max-(completion-)tokens and "
                 "re-run with --retry-failed if you want them regenerated")
        if len(truncated) > 0.02 * len(rows):
            ok = False

    log.info(f"\nRESULT for {path}: {'PASS' if ok else 'NEEDS REVIEW'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", nargs="+", required=True)
    ap.add_argument("--master", default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--expected-per-cell", type=int, default=50)
    ap.add_argument("--truncation-char-threshold", type=int, default=12000)
    args = ap.parse_args()

    all_ok = all(qc_file(p, args.expected_per_cell, args.truncation_char_threshold)
                 for p in args.new)

    if args.merge:
        if not args.master:
            log.error("\n--merge requires --master"); sys.exit(1)
        if not all_ok:
            log.error("\nNOT MERGING - a file failed QC. Fix, then re-run with --merge."); sys.exit(1)
        existing = set()
        try:
            with open(args.master) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            existing.add(json.loads(line)["generation_id"])
                        except Exception:
                            pass
        except FileNotFoundError:
            pass
        added, dupes = 0, 0
        with open(args.master, "a") as out:
            for path in args.new:
                for r in load(path):
                    if r["generation_id"] in existing:
                        dupes += 1; continue
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                    existing.add(r["generation_id"]); added += 1
        log.info(f"\nMERGED {added} records into {args.master} ({dupes} dupes skipped).")
        log.info("Next: re-run pipeline from Stage 1.")
    else:
        log.info(f"\n{'='*64}\nQC complete. {'ALL PASS' if all_ok else 'SOME NEED REVIEW'}. "
                 f"No merge performed.")


if __name__ == "__main__":
    main()
