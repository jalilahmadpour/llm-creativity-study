# REVISION EXPERIMENTS — RUNBOOK (PONE-D-26-16916)

Add **two models** to the study, validate the new data, re-run the pipeline, and
send results back so I can rebuild the manuscript and the reviewer-response letter.

**Models (finalized):**
- **GPT-5.5** via the OpenAI API — reasoning model, default temperature, 750 gens.
- **Gemma 3 27B Instruct QAT** via LM Studio — temperature-swept (0.7/1.0/1.3),
  2,250 gens, $0.

Plus the robustness analyses (Stages 9–12) for the two "reject" reviewers.

Everything is locked against your real `raw_generations.jsonl` (UUID ids,
0-indexed `generation_index`, 4000-token cap for chat models, no system prompt,
Chat Completions API). The scripts reproduce that schema exactly (verified
field-for-field).

---

## 0. CONFIG (all decided — nothing left to confirm)

- Open-source model: **Gemma 3 27B Instruct QAT**. Load it in LM Studio with the
  **context length set to 8192** (the 131072 max just wastes memory; you only need
  ~4,200 to fit a 120-token prompt + 4000-token output). Do **not** use the
  "Gemma 3 27B Instruct" build whose max context is 2048 — it would truncate long
  outputs below the study's 4000-token cap.
- GPT-5.5: `--max-completion-tokens 16000` (safe, generous; billed on actual use).
- GPT-5.5 delivery: **Batch API recommended** (50% cheaper, same outputs). The
  synchronous script is the simpler alternative. Both are in `scripts/`.

---

## 1. SETUP (once)

```bash
cd /path/to/llm-creativity-study-main
pip install -r scripts/requirements.txt        # includes the openai client

# Confirm your ORIGINAL data + embedding caches are present locally (real files,
# not LFS pointers). If any are pointers:  git lfs pull
#   data/raw_generations.jsonl
#   data/processed/with_semantic.jsonl
#   embeddings/<model>/...      (Stage 6 caches; if absent, Stage 6 re-embeds — fine)

# Back up the master before anything touches it:
cp data/raw_generations.jsonl data/raw_generations.backup.jsonl
```

---

## 2. PART A — GENERATE GPT-5.5 (OpenAI API)

GPT-5.5 is a reasoning model and supports only the default temperature, so the
scripts do **not** send a temperature. 750 generations either way.

```bash
export OPENAI_API_KEY=sk-...
```

**Choose ONE delivery path:**

**Option A1 — Batch API (recommended, ~50% cheaper):**

First a real 4-request batch smoke test (~5 cents) that exercises the FULL batch
round-trip — this is the safeguard against burning credits on a misconfig:
```bash
python scripts/00_generate_gpt55_batch.py \
    --prompts prompts/prompts.json --output /tmp/gpt55_smoke.jsonl \
    --model gpt-5.5 --max-completion-tokens 16000 --limit 4
# inspect /tmp/gpt55_smoke.jsonl: 4 records, success=true, clean raw_response,
# api_metadata.finish_reason == "stop". (The request-building and response-parsing
# are already unit-tested offline; this just confirms the live API + round-trip.)
```
Then the full batch (note the DIFFERENT --output, which uses its own state file):
```bash
python scripts/00_generate_gpt55_batch.py \
    --prompts prompts/prompts.json \
    --output data/raw_generations_gpt55.jsonl \
    --model gpt-5.5 --reps 50 --max-completion-tokens 16000
```
Builds + uploads the 750 requests, submits the batch, then polls until done and
writes the file. Re-run the same command anytime to resume polling/fetching. Add
`--no-wait` to submit and come back later; `--resubmit` to start a fresh batch.
(A guardrail refuses to reuse the smoke-test state for the full run.)

**Option A2 — Synchronous (simpler, full price):**
```bash
python scripts/00_generate_gpt55.py \
    --prompts prompts/prompts.json \
    --output data/raw_generations_gpt55.jsonl \
    --model gpt-5.5 --reps 50 --max-completion-tokens 16000
```
Resumable (re-run to continue); add `--retry-failed` to regenerate failed cells.

---

## 3. PART B — GENERATE Gemma 3 27B Instruct QAT (LM Studio)

Temperature-swept (`0.7 1.0 1.3`) so Gemma becomes your **second** model with
full three-temperature coverage — the key answer to the temperature-confound
criticism. 2,250 generations, $0, ~1–2 days local.

**In LM Studio (one-time):**
1. Use **Gemma 3 27B Instruct QAT** (NOT the 2048-context build, NOT a
   "-thinking"/reasoning model).
2. **Developer** tab -> **Start Server** (leave `http://localhost:1234`).
3. **Load** the model with **context length = 8192**; copy the exact "model
   identifier" it shows.

```bash
python scripts/00_generate_opensource.py \
    --prompts prompts/prompts.json \
    --output data/raw_generations_oss.jsonl \
    --api-model-id "gemma-3-27b-instruct-qat" \
    --model-slug "gemma-3-27b-instruct-qat" \
    --reps 50 \
    --temperatures 0.7 1.0 1.3 \
    --max-tokens 4000
```

- Replace `--api-model-id` with the exact identifier LM Studio shows if different.
- Resumable; keep LM Studio's server running. Run it overnight; `--retry-failed`
  regenerates any failed cells.
- The script strips/warns on `<think>` blocks (Gemma shouldn't produce any).
- **Minimum-hassle fallback:** `--temperatures 0.7` -> 750 gens. If you choose
  this, tell me and I'll exclude Gemma from the RQ2 temperature analysis (still
  helps RQ1/RQ3). The three-temperature run is much stronger.

---

## 4. PART C — QC AND MERGE

**Always QC before merging.**
```bash
python scripts/00b_merge_and_qc.py \
    --new data/raw_generations_gpt55.jsonl data/raw_generations_oss.jsonl \
    --expected-per-cell 50
```
Checks: 13-field schema, cell counts (every cell = 50), success rate (>=97%),
**reasoning-trace leakage** (open anything flagged), **truncation**
(`finish_reason` = `length`/`max_tokens` — if GPT-5.5 shows any, raise
`--max-completion-tokens` and re-run with `--retry-failed`).

**Also eyeball 8–10 `raw_response` values per file** — clean concept descriptions,
no "let me think…", no preamble, no `<think>`.

**When QC passes, merge:**
```bash
python scripts/00b_merge_and_qc.py \
    --new data/raw_generations_gpt55.jsonl data/raw_generations_oss.jsonl \
    --master data/raw_generations.jsonl --merge
```

---

## 5. PART D — RE-RUN THE PIPELINE

Do **not** regenerate `calibration_concepts_expanded.json` or `prompts.json`
(must stay byte-identical). Run Stages 1–3 as you did originally, then:
```bash
cd data/
bash ../scripts/run_analysis_pipeline.sh ../scripts auto
```
Stages 2/4/5/6 process only the new records; 3/7/8 re-aggregate; 9–12 are the
robustness analyses. ~30–60 min on a GPU (mostly Stage 6 embedding new records).

---

## 6. PART E — WHAT TO SEND ME

**Regenerated result files:** `results/final_report.json`,
`results/cross_comparisons.json`, `results/posthoc_by_model.json`,
`results/posthoc_by_prompt_type.json`, `results/posthoc_by_temperature.json`,
`results/domain_report.json`, `embeddings/semantic_report.json`

**New robustness files:** `results/robustness_report.json`,
`results/threshold_sensitivity.json`, `results/temperature_correlations.json`,
`results/dimension_consistency.json`

**Plus a short note:** final **N** after filtering; **GPT-5.5 success rate** (and
Gemma's, if any failures); the exact `gpt-5.5` string and the Gemma identifier
used; the Stage 1 validation output for the merged dataset.

Figures aren't needed yet — I'll specify which to regenerate after seeing the
numbers, then produce the manuscript diff (Table 1 row, abstract N + model list,
Methods paragraph noting both models added at revision with the generation date
and a temporal-gap disclosure, RQ1/RQ2/RQ3 results, rewritten Conclusion), the S1
parameters table, the consolidated code diff, and the rewritten responses to
Reviewers #3 and #5 plus the strengthened RQ2 response to #4/#6.

---

## 7. COST & TIME

| Item | Cost | Wall time |
|---|---|---|
| GPT-5.5, 750 gens, Batch API | ~$25–40 | <24 h |
| GPT-5.5, 750 gens, synchronous | ~$50–80 | a few hours |
| Gemma 2,250 gens (3 temps), local | $0 | ~1–2 days local |
| Gemma 750 gens (1 temp), local | $0 | ~8–12 h local |
| Pipeline re-run (Stages 1–12) | $0 | ~30–60 min GPU |
| Manuscript + letter rebuild (me) | — | ~2–3 days after results |

Deadline **Jun 28 2026** — generation done by mid-June leaves comfortable margin.

---

## 8. TROUBLESHOOTING

- **GPT-5.5 truncation (`finish_reason: length`)** -> raise
  `--max-completion-tokens`, re-run with `--retry-failed` (sync) or `--resubmit` (batch).
- **GPT-5.5 temperature error** -> don't pass a temperature; the scripts omit it.
- **Batch status `failed`/`expired`** -> re-run with `--resubmit`; check
  `client.batches.retrieve(<id>)`.
- **LM Studio "connection refused"** -> server not running or wrong `--base-url`.
- **Gemma outputs cut short** -> you loaded the 2048-context build or set a small
  context; reload at 8192.
- **`<think>` warning** -> you loaded a reasoning model; switch to the instruct one.
- **QC "cells off target"** -> some cells failed; re-run with `--retry-failed`, re-QC.
- **Stage 9 missing `.npy`** -> embedding caches absent; re-run Stage 6, then Stage 9.
- **Anything ambiguous** -> stop and ask me. Don't guess.
