# How to push this to GitHub (and cut the Zenodo release)

I can't push to your GitHub from here — that needs your account credentials, which I don't have and shouldn't. Everything is staged and ready; below are the exact commands to run on your machine. **One file needs your attention** (see the data note).

## ⚠ Data note — read first

`data/raw_generations.jsonl` in this package is the **original 6,703-analysis / 6,770-raw** dataset (43 MB, real data — not an LFS pointer). The two added models (GPT-5.5, Gemma-3-27B) were generated on **your** machine, so the full **9,770-record** file lives there, not here. Everything else in this package (results, embeddings, paper, README, CITATION) already reflects the full seven-model / N = 9,666 run.

So: when you push, make sure `data/raw_generations.jsonl` is **your** 9,770-record file. The two options below handle this differently.

---

## Option A (recommended) — update your existing clone

Your existing local clone already has git history, the remote, Git-LFS configured, and the full 9,770-record data. Just copy the updated files over it:

```bash
cd /path/to/your/llm-creativity-study      # your existing clone
git lfs install
git pull

# Copy these from this package over your clone (NOT data/raw_generations.jsonl — keep yours):
#   results/   embeddings/semantic_report.json   paper/
#   README.md   CITATION.cff   Characterizing_..._FINAL.docx   RUNBOOK_revision_experiments.md
#   scripts/   prompts/        (if your clone is older than the revision)

git add results embeddings paper README.md CITATION.cff Characterizing_*.docx RUNBOOK_revision_experiments.md scripts prompts
git status                                   # review what changed
git commit -m "Revision (PONE-D-26-16916): 7 models, N=9,666; add post-hoc, robustness, threshold, temperature, grammar audit; revised manuscript + figures"
git push origin main                         # or 'master'
```

## Option B — push this package as the repository

Only if you want this package to *become* the repo contents. **Replace the raw data first.**

```bash
cd llm-creativity-study                      # this package
cp /path/to/your/full_9770_record/raw_generations.jsonl data/raw_generations.jsonl   # <-- your real data
git init && git lfs install                  # .gitattributes already tracks *.jsonl via LFS
git add -A
git commit -m "Revised submission (7 models, N=9,666)"
git remote add origin https://github.com/jalilahmadpour/llm-creativity-study.git
git push -u origin main --force              # overwrites the remote history — use deliberately
```

---

## Cut a release so Zenodo archives it

Zenodo creates a **new versioned DOI under the concept DOI 10.5281/zenodo.20618235** each time you publish a GitHub release (the integration must be enabled for the repo at zenodo.org → GitHub).

```bash
git tag -a v2.0 -m "Revised submission: 7 models, N=9,666"
git push origin v2.0
```
Then on GitHub: **Releases → Draft a new release → choose tag v2.0 → Publish release.** Zenodo will archive it automatically.

After it appears on Zenodo, confirm the archived `raw_generations.jsonl` is the **real 9,770-record file** (open it on Zenodo), not an LFS pointer — Zenodo packages the release tarball, which can capture LFS pointers if the data wasn't materialized. If it's a pointer, upload the real file to the Zenodo record manually.

## Authentication tips

- HTTPS push prompts for a **Personal Access Token** (not your password): GitHub → Settings → Developer settings → Tokens. Use it as the password.
- Or use SSH: `git remote set-url origin git@github.com:jalilahmadpour/llm-creativity-study.git`.
