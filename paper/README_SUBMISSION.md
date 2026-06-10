# JAIR Submission Package

## How to compile

### Option A: Overleaf (recommended)
1. Go to https://www.overleaf.com/read/hycbzkdksrzz#8106d4
2. Click "Menu" → "Copy Project"
3. Delete the sample content files
4. Upload these files:
   - main.tex → replace the sample .tex file
   - references.bib → add to project
   - figures/*.png → create figures/ folder and upload all PNGs
5. Set main.tex as the main document
6. Compile with pdfLaTeX

### Option B: Local compilation
Requires: texlive-full or equivalent with acmart package
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Submission to JAIR
1. Compile to PDF
2. Go to https://www.jair.org/index.php/jair/submission/wizard
3. Register/login
4. Select Section: "Articles"
5. Upload the PDF
6. Fill in the 3 mandatory questions (see below)
7. Submit

## Mandatory Questions for JAIR Submission Form

### Q1: Why is your work important? (≤150 words)
This work provides the first comprehensive multi-dimensional characterization of
LLM-generated scientific concept descriptions, measuring 39 metrics across five
dimensions on 6,703 outputs from five state-of-the-art models. Unlike prior work
that conflates embedding distance with novelty, we demonstrate that structural
variation between models dominates semantic variation by 4-25x in effect size,
and that cross-model embedding consistency is only moderate (ρ = 0.39-0.67).
These calibrated measurements provide a rigorous empirical foundation for future
research on LLM conceptual generation, enabling researchers to ground claims in
verified measurements. The complete dataset, 8-stage pipeline, and results are
publicly available for reproducibility.

### Q2: Closest JAIR papers (≤150 words)
[You need to search JAIR archives and fill this in. Look for papers on:
- LLM evaluation methodology
- Computational creativity assessment
- Embedding-based text analysis
Search at https://www.jair.org/index.php/jair/issue/archive]

### Q3: Prior publication
No part of this paper has been previously published or is under review elsewhere.
This is a first-time submission to JAIR.
