#!/usr/bin/env python3
"""
Stage 0: Generation — Open-source model via LM Studio (revision addition)
=========================================================================
Generates the open-source-model condition using a local model served by
LM Studio's OpenAI-compatible server. Writes the EXACT 13-field schema your
original raw_generations.jsonl uses (UUID generation_id, 0-indexed
generation_index, matching api_metadata) so it merges cleanly.

This model is treated as a TEMPERATURE-SWEPT model (like gpt-4.1): run it at
0.7, 1.0, and 1.3 to give RQ2 a second model with full three-temperature
coverage. -> 5 x 3 x 3 x 50 = 2,250 generations. Token cap 4000, matching the
study's standard chat models.

PREREQUISITES (LM Studio)
1. Download a standard *instruct* model (Qwen2.5-32B-Instruct recommended; NOT a
   reasoning / "-thinking" / Coder model) so output is clean scientific prose.
2. Developer tab -> Start Server (default http://localhost:1234).
3. Load the model; note its exact "model identifier" -> pass as --api-model-id.

USAGE
    python 00_generate_opensource.py \
        --prompts prompts/prompts.json \
        --output data/raw_generations_oss.jsonl \
        --api-model-id "qwen2.5-32b-instruct" \
        --model-slug "qwen2.5-32b-instruct" \
        --reps 50 --temperatures 0.7 1.0 1.3 \
        --max-tokens 4000

Resumable: re-running skips (domain,prompt_type,temperature,index) cells done.
For the minimum-hassle single-temperature variant, pass --temperatures 0.7
(-> 750) and tell Claude to adjust the RQ2 framing.
"""
import os, json, time, argparse, logging, sys, re, uuid
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
DOMAINS = ["physics", "biology", "mathematics", "philosophy", "economics"]
PROMPT_TYPES = ["direct_invention", "discovery_framing", "theoretical_framework"]
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_failed(path):
    if not os.path.exists(path):
        return
    good = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                if json.loads(line).get("success"):
                    good.append(line)
            except Exception:
                pass
    with open(path, "w") as f:
        for line in good:
            f.write(line + "\n")


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done.add((r["domain"], r["prompt_type"],
                              float(r["temperature"]), r["generation_index"]))
                except Exception:
                    pass
    return done


def strip_reasoning(text):
    if not text:
        return text, False
    had = bool(THINK_RE.search(text))
    return THINK_RE.sub("", text).strip(), had


def extract_usage(resp):
    u = getattr(resp, "usage", None)
    pt = getattr(u, "prompt_tokens", 0) or 0 if u else 0
    ct = getattr(u, "completion_tokens", 0) or 0 if u else 0
    return pt, ct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--api-model-id", required=True)
    ap.add_argument("--model-slug", default=None)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--temperatures", type=float, nargs="+", required=True)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--api-key", default="lm-studio")
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--retry-failed", action="store_true",
                    help="Drop previously-failed records and regenerate those cells")
    args = ap.parse_args()
    slug = args.model_slug or args.api_model_id

    try:
        from openai import OpenAI
    except ImportError:
        log.error("pip install openai"); sys.exit(1)
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)

    if args.retry_failed:
        strip_failed(args.output)
    prompts = json.load(open(args.prompts))["prompts"]
    done = load_done(args.output)
    log.info(f"Resuming: {len(done)} successful generations already on disk")

    total = len(DOMAINS) * len(PROMPT_TYPES) * len(args.temperatures) * args.reps
    written, think_hits = 0, 0
    out = open(args.output, "a")
    for domain in DOMAINS:
        for ptype in PROMPT_TYPES:
            prompt_text = prompts[domain][ptype]["prompt"]
            for temp in args.temperatures:
                for i in range(args.reps):                   # 0-indexed
                    if (domain, ptype, float(temp), i) in done:
                        continue
                    text, finish, errors = "", None, []
                    pt = ct = 0
                    attempts = 0
                    t0 = time.time()
                    for attempt in range(1, args.max_retries + 1):
                        attempts = attempt
                        try:
                            resp = client.chat.completions.create(
                                model=args.api_model_id,
                                messages=[{"role": "user", "content": prompt_text}],
                                temperature=temp, max_tokens=args.max_tokens)
                            raw = resp.choices[0].message.content or ""
                            text, had = strip_reasoning(raw)
                            if had:
                                think_hits += 1
                            finish = resp.choices[0].finish_reason
                            pt, ct = extract_usage(resp)
                            if text and text.strip():
                                break
                            errors.append({"attempt": attempt, "error": "empty content",
                                           "type": "empty"})
                            log.warning(f"{domain}/{ptype}/t{temp}/{i}: empty (attempt {attempt})")
                        except Exception as e:
                            errors.append({"attempt": attempt, "error": str(e),
                                           "type": "exception"})
                            log.warning(f"{domain}/{ptype}/t{temp}/{i}: error {attempt}: {e}")
                            time.sleep(2 ** attempt)
                    latency_ms = int((time.time() - t0) * 1000)
                    ok = bool(text and text.strip())
                    rec = {
                        "generation_id": str(uuid.uuid4()),
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "llm_model": slug, "provider": "local_lmstudio",
                        "domain": domain, "prompt_type": ptype,
                        "prompt_text": prompt_text,
                        "temperature": float(temp),
                        "generation_index": i,
                        "raw_response": text if ok else None,
                        "response_length": len(text) if ok else 0,
                        "success": ok,
                        "api_metadata": {
                            "model": args.api_model_id, "provider": "local_lmstudio",
                            "temperature": float(temp), "attempts": attempts,
                            "errors": errors, "latency_ms": latency_ms,
                            "finish_reason": finish, "prompt_tokens": pt,
                            "completion_tokens": ct, "reasoning_tokens": 0,
                            "rate_limit_wait_ms": 0, "served_by": "lm_studio",
                            "base_url": args.base_url,
                        },
                    }
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
                    written += 1
                    if written % 25 == 0:
                        log.info(f"  {written} written ({len(done)+written}/{total} total)")
    out.close()
    if think_hits:
        log.warning(f"NOTE: stripped <think> blocks from {think_hits} responses. You likely "
                    f"loaded a REASONING model; verify samples or switch to an instruct model.")
    log.info(f"Done. {written} new generations -> {args.output}")
    log.info("Next: scripts/00b_merge_and_qc.py to validate and merge.")


if __name__ == "__main__":
    main()
