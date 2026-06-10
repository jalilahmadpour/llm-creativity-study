#!/usr/bin/env python3
"""
Stage 0: Generation — GPT-5.5 (revision addition)
==================================================
Generates the GPT-5.5 condition: 5 domains x 3 prompt types x 50 reps = 750
outputs, in the EXACT 13-field schema your original raw_generations.jsonl uses
(UUID generation_id, 0-indexed generation_index, matching api_metadata).

GPT-5.5 is a reasoning-class model (defaults to medium reasoning effort) and,
like gpt-5.2-chat-latest and o4-mini in your study, supports only the default
temperature. It is therefore run at default temperature (temperature NOT passed;
stored as null) via the SAME Chat Completions API used for all your OpenAI models.

USAGE
    export OPENAI_API_KEY=sk-...
    python 00_generate_gpt55.py \
        --prompts prompts/prompts.json \
        --output data/raw_generations_gpt55.jsonl \
        --model gpt-5.5 --reps 50 \
        --max-completion-tokens 16000

Resumable: re-running skips generation_ids already present in --output.

NOTES
* --max-completion-tokens caps reasoning + visible output. It is set generously
  (16000) so reasoning tokens never truncate the visible answer (mirrors how
  o4-mini ran uncapped in practice). QC checks finish_reason to confirm nothing
  truncated; if any record shows finish_reason "length", raise this and re-run.
* No system prompt and no top_p are sent (your original run set neither).
"""
import os, json, time, argparse, logging, sys, uuid
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
DOMAINS = ["physics", "biology", "mathematics", "philosophy", "economics"]
PROMPT_TYPES = ["direct_invention", "discovery_framing", "theoretical_framework"]


def strip_failed(path):
    """Rewrite the output file keeping only successful records (for --retry-failed)."""
    if not os.path.exists(path):
        return
    good = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if r.get("success"):
                    good.append(line)
            except Exception:
                pass
    with open(path, "w") as f:
        for line in good:
            f.write(line + "\n")


def load_done(path):
    """Cells (domain,prompt_type,index) that already have a record on disk."""
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done.add((r["domain"], r["prompt_type"], r["generation_index"]))
                except Exception:
                    pass
    return done


def extract_usage(resp):
    u = getattr(resp, "usage", None)
    pt = ct = rt = 0
    if u is not None:
        pt = getattr(u, "prompt_tokens", 0) or 0
        ct = getattr(u, "completion_tokens", 0) or 0
        details = getattr(u, "completion_tokens_details", None)
        if details is not None:
            rt = getattr(details, "reasoning_tokens", 0) or 0
    return pt, ct, rt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="gpt-5.5")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--max-completion-tokens", type=int, default=16000)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--retry-failed", action="store_true",
                    help="Drop previously-failed records and regenerate those cells")
    args = ap.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        log.error("pip install openai"); sys.exit(1)
    client = OpenAI()

    if args.retry_failed:
        strip_failed(args.output)
    prompts = json.load(open(args.prompts))["prompts"]
    done = load_done(args.output)
    log.info(f"Resuming: {len(done)} successful generations already on disk")

    total = len(DOMAINS) * len(PROMPT_TYPES) * args.reps
    written = 0
    out = open(args.output, "a")
    for domain in DOMAINS:
        for ptype in PROMPT_TYPES:
            prompt_text = prompts[domain][ptype]["prompt"]
            for i in range(args.reps):                       # 0-indexed, matches your data
                if (domain, ptype, i) in done:
                    continue
                text, finish, errors = "", None, []
                pt = ct = rt = 0
                attempts = 0
                t0 = time.time()
                for attempt in range(1, args.max_retries + 1):
                    attempts = attempt
                    try:
                        resp = client.chat.completions.create(
                            model=args.model,
                            messages=[{"role": "user", "content": prompt_text}],
                            max_completion_tokens=args.max_completion_tokens,
                        )  # temperature intentionally not passed (default only)
                        msg = resp.choices[0].message
                        text = (msg.content or "")
                        finish = resp.choices[0].finish_reason
                        pt, ct, rt = extract_usage(resp)
                        if text and text.strip():
                            break
                        errors.append({"attempt": attempt, "error": "empty content",
                                       "type": "empty"})
                        log.warning(f"{domain}/{ptype}/{i}: empty (attempt {attempt})")
                    except Exception as e:
                        errors.append({"attempt": attempt, "error": str(e),
                                       "type": "exception"})
                        log.warning(f"{domain}/{ptype}/{i}: error {attempt}: {e}")
                        time.sleep(2 ** attempt)
                latency_ms = int((time.time() - t0) * 1000)
                ok = bool(text and text.strip())
                rec = {
                    "generation_id": str(uuid.uuid4()),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "llm_model": args.model, "provider": "openai",
                    "domain": domain, "prompt_type": ptype,
                    "prompt_text": prompt_text,
                    "temperature": None,
                    "generation_index": i,
                    "raw_response": text if ok else None,
                    "response_length": len(text) if ok else 0,
                    "success": ok,
                    "api_metadata": {
                        "model": args.model, "provider": "openai",
                        "temperature": None, "attempts": attempts, "errors": errors,
                        "latency_ms": latency_ms, "finish_reason": finish,
                        "prompt_tokens": pt, "completion_tokens": ct,
                        "reasoning_tokens": rt, "rate_limit_wait_ms": 0,
                    },
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
                written += 1
                if written % 25 == 0:
                    log.info(f"  {written} written ({len(done)+written}/{total} total)")
    out.close()
    log.info(f"Done. {written} new generations -> {args.output}")
    log.info("Next: scripts/00b_merge_and_qc.py to validate and merge.")


if __name__ == "__main__":
    main()
