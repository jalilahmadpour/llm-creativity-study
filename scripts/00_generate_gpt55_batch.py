#!/usr/bin/env python3
"""
Stage 0 (Batch): Generation — GPT-5.5 via the OpenAI Batch API (50% cheaper)
============================================================================
Same model, parameters, and 13-field output schema as 00_generate_gpt55.py;
only the delivery mechanism differs. Use this OR the synchronous script.

SMOKE TEST FIRST (strongly recommended, ~5 cents):
    python scripts/00_generate_gpt55_batch.py \
        --prompts prompts/prompts.json --output /tmp/gpt55_smoke.jsonl \
        --model gpt-5.5 --max-completion-tokens 16000 --limit 4
  This runs the FULL batch round-trip (build -> upload -> submit -> poll ->
  download -> parse -> schema) on just 4 requests. Inspect /tmp/gpt55_smoke.jsonl:
  4 records, success=true, clean raw_response, finish_reason "stop". If good, run
  the full batch below (note the DIFFERENT --output, which uses its own state).

FULL RUN:
    python scripts/00_generate_gpt55_batch.py \
        --prompts prompts/prompts.json --output data/raw_generations_gpt55.jsonl \
        --model gpt-5.5 --reps 50 --max-completion-tokens 16000

  1st run builds+uploads+submits, saves a state file, then polls and writes.
  Re-run the same command to resume polling/fetching. --no-wait submits and exits;
  --resubmit forces a fresh batch.

NOTE: # VERIFY that the Batch endpoint accepts gpt-5.5 with max_completion_tokens
and no temperature (it should, per OpenAI's GPT-5.5 changelog). The smoke test
confirms this for real before you spend on the full run.
"""
import os, json, time, argparse, logging, sys, uuid
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
DOMAINS = ["physics", "biology", "mathematics", "philosophy", "economics"]
PROMPT_TYPES = ["direct_invention", "discovery_framing", "theoretical_framework"]
SEP = "__"
TERMINAL = {"completed", "failed", "expired", "cancelled"}


def cid(domain, ptype, i):
    return f"{domain}{SEP}{ptype}{SEP}{i}"


def cells(reps, limit=None):
    """Yield (domain, prompt_type, rep_index) in a deterministic order,
    truncated to `limit` cells if given. rep_index is the 0-based generation_index."""
    n = 0
    for domain in DOMAINS:
        for ptype in PROMPT_TYPES:
            for k in range(reps):
                if limit is not None and n >= limit:
                    return
                yield domain, ptype, k
                n += 1


def build_input(prompts, model, reps, max_ct, limit, path):
    n = 0
    with open(path, "w") as f:
        for domain, ptype, k in cells(reps, limit):
            ptext = prompts[domain][ptype]["prompt"]
            req = {"custom_id": cid(domain, ptype, k),
                   "method": "POST", "url": "/v1/chat/completions",
                   "body": {"model": model,
                            "messages": [{"role": "user", "content": ptext}],
                            "max_completion_tokens": max_ct}}
            f.write(json.dumps(req, ensure_ascii=False) + "\n")
            n += 1
    return n


def records_from_batch_text(output_text, error_text, prompts, model, reps, limit):
    """PURE function (no network): map batch output/error JSONL text to the
    13-field schema. Testable offline."""
    results, errors = {}, {}
    for line in (output_text or "").splitlines():
        if line.strip():
            o = json.loads(line); results[o["custom_id"]] = o
    for line in (error_text or "").splitlines():
        if line.strip():
            o = json.loads(line); errors[o["custom_id"]] = o

    recs, ok_count = [], 0
    for domain, ptype, k in cells(reps, limit):
        ptext = prompts[domain][ptype]["prompt"]
        key = cid(domain, ptype, k)
        text, finish, pt, ct, rt, errs = "", None, 0, 0, 0, []
        o = results.get(key)
        if o and o.get("response") and o["response"].get("status_code") == 200:
            body = o["response"]["body"]; ch = body["choices"][0]
            text = (ch["message"].get("content") or "")
            finish = ch.get("finish_reason")
            u = body.get("usage", {}) or {}
            pt = u.get("prompt_tokens", 0) or 0
            ct = u.get("completion_tokens", 0) or 0
            rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
        elif key in errors:
            errs.append({"attempt": 1, "error": json.dumps(errors[key].get("error")),
                         "type": "batch_error"})
        else:
            errs.append({"attempt": 1, "error": "missing from batch output",
                         "type": "missing"})
        ok = bool(text and text.strip())
        if ok:
            ok_count += 1
        recs.append({
            "generation_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "llm_model": model, "provider": "openai",
            "domain": domain, "prompt_type": ptype, "prompt_text": ptext,
            "temperature": None, "generation_index": k,
            "raw_response": text if ok else None,
            "response_length": len(text) if ok else 0, "success": ok,
            "api_metadata": {"model": model, "provider": "openai", "temperature": None,
                             "attempts": 1, "errors": errs, "latency_ms": None,
                             "finish_reason": finish, "prompt_tokens": pt,
                             "completion_tokens": ct, "reasoning_tokens": rt,
                             "rate_limit_wait_ms": 0, "delivery": "batch"},
        })
    return recs, ok_count


def fetch_and_write(client, batch, prompts, model, reps, limit, output):
    out_text = ""
    if batch.output_file_id:
        c = client.files.content(batch.output_file_id).read()
        out_text = c.decode("utf-8") if isinstance(c, bytes) else c
    err_text = ""
    if getattr(batch, "error_file_id", None):
        c = client.files.content(batch.error_file_id).read()
        err_text = c.decode("utf-8") if isinstance(c, bytes) else c
    recs, ok = records_from_batch_text(out_text, err_text, prompts, model, reps, limit)
    with open(output, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log.info(f"Wrote {len(recs)} records ({ok} successful) -> {output}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="gpt-5.5")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--max-completion-tokens", type=int, default=16000)
    ap.add_argument("--limit", type=int, default=None,
                    help="Only build/parse the first N requests (for a cheap smoke test)")
    ap.add_argument("--state-file", default=None)
    ap.add_argument("--poll-interval", type=int, default=60)
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--resubmit", action="store_true")
    args = ap.parse_args()
    state_file = args.state_file or (args.output + ".batchstate.json")

    try:
        from openai import OpenAI
    except ImportError:
        log.error("pip install openai"); sys.exit(1)
    client = OpenAI()
    prompts = json.load(open(args.prompts))["prompts"]

    state = {}
    if os.path.exists(state_file) and not args.resubmit:
        state = json.load(open(state_file))
        # Guardrail: refuse to reuse a state file built for a different config.
        if state and (state.get("reps") != args.reps or state.get("limit") != args.limit):
            log.error(f"State file {state_file} was for reps={state.get('reps')} "
                      f"limit={state.get('limit')}, but you passed reps={args.reps} "
                      f"limit={args.limit}. Use a different --output for the smoke test, "
                      f"or pass --resubmit to start a fresh batch.")
            sys.exit(1)

    if "batch_id" not in state:
        input_path = args.output + ".batchinput.jsonl"
        n = build_input(prompts, args.model, args.reps, args.max_completion_tokens,
                        args.limit, input_path)
        log.info(f"Built {n} requests -> {input_path}; uploading...")
        up = client.files.create(file=open(input_path, "rb"), purpose="batch")
        batch = client.batches.create(input_file_id=up.id,
                                      endpoint="/v1/chat/completions",
                                      completion_window="24h")
        state = {"batch_id": batch.id, "input_file_id": up.id, "reps": args.reps,
                 "limit": args.limit, "submitted_at": datetime.now(timezone.utc).isoformat()}
        json.dump(state, open(state_file, "w"), indent=2)
        log.info(f"Submitted batch {batch.id} ({n} requests; state -> {state_file})")
        if args.no_wait:
            log.info("Submitted. Re-run this command later to fetch results."); return

    bid = state["batch_id"]
    while True:
        batch = client.batches.retrieve(bid)
        rc = getattr(batch, "request_counts", None)
        log.info(f"batch {bid}: status={batch.status}" + (f" counts={rc}" if rc else ""))
        if batch.status in TERMINAL:
            break
        if args.no_wait:
            log.info("Not complete yet; re-run later."); return
        time.sleep(args.poll_interval)

    if batch.status != "completed":
        log.error(f"Batch ended status={batch.status}. Inspect "
                  f"client.batches.retrieve('{bid}'); --resubmit to retry."); return
    fetch_and_write(client, batch, prompts, args.model,
                    state.get("reps", args.reps), state.get("limit", args.limit), args.output)
    log.info("Next: scripts/00b_merge_and_qc.py to validate and merge.")


if __name__ == "__main__":
    main()
