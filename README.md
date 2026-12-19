# Few-Shot Domain Adaptation of CLIP & SigLIP (CENG 463 Term Project — C1)

> **Research Question:** With 1, 4, and 16 labeled examples per class, how do zero-shot classification, linear probing, and lightweight adaptation methods rank across EuroSAT, DTD, and Flowers102?

Starting paper: **CLIP's Visual Embedding Projector is a Few-shot Cornucopia (ProLIP)** — [arXiv:2410.05270](https://arxiv.org/abs/2410.05270)

## Overview
This repository contains the reproducible codebase, experiment logs, figures, and Springer LNCS LaTeX manuscript for our CENG 463 Machine Learning term project.

We systematically evaluate six methods across two vision-language backbones (**CLIP ViT-B/16** and **SigLIP ViT-B/16**) on three domain-shifted benchmarks (**EuroSAT**, **DTD**, **Flowers102**) in the $K \in \{1, 4, 16\}$-shot regimes over **5 random seeds** (`42, 123, 456, 789, 1024`):
1. **Zero-Shot** (prompt-ensemble text prototypes)
2. **Linear Probe** (L2-regularized linear classifier tuned on validation split)
3. **Tip-Adapter** (training-free key-value cache adapter)
4. **Tip-Adapter-F** (fine-tuned key-value cache adapter)
5. **CLIP-Adapter** (residual bottleneck feature adapter)
6. **ProLIP** (fine-tuning only the visual embedding projector $W$ with proximity regularization $\lambda \lVert W - W_0 \rVert_F^2$)

## Repository Structure
```text
├── README.md                 # Project overview, reproducibility & deliverables
├── PROTOCOL.md               # Frozen pre-experiment evaluation protocol
├── requirements.txt          # Pinned Python dependencies
├── configs/                  # YAML experiment configurations
├── src/
│   ├── data/                 # Dataset loaders, seeded few-shot splits, prompt templates
│   ├── models/               # CLIP / SigLIP wrappers & pre/post-projection extractors
│   ├── methods/              # Adaptation algorithms (zero_shot, linear_probe, tip_adapter, clip_adapter, prolip)
│   ├── evaluation/           # Metrics (Acc, Macro-F1), McNemar/Holm & Global Wilcoxon tests
│   └── utils/                # Seeding, I/O, caching, logging
├── scripts/                  # Feature extraction, main experiments, ablations, plotting
├── notebooks/                # Google Colab T4 end-to-end experiment notebook
├── demo/                     # Interactive local live demo web app (zero extra web deps)
├── slides/                   # 16:9 LaTeX Beamer presentation (presentation.tex & .pdf)
├── tests/                    # Pytest unit & smoke tests (230+ tests)
├── results/                  # Real 5-seed CSV/JSON outputs, ablations & predictions
└── paper/                    # Springer LNCS manuscript (main.tex, main.pdf, refs.bib, figures/, tables/)
```

## Team (IZTECH — Department of Computer Engineering, CENG 463)
- **İhsan Yağız Sakızlıoğlu** (`300201071`)
- **Arda Beri** (`300206011`)
- **Efran Efe Akbuga** (`300206004`)

## Quickstart

### Local (Development & Unit Tests)
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest
```

### Google Colab T4 GPU (Full Feature Extraction & Experiments)
Open [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) in Google Colab with a **T4 GPU** runtime and run all cells. It extracts CLIP ViT-B/16 and SigLIP ViT-B/16 features for EuroSAT, DTD, and Flowers102, runs all 6 adaptation methods across 1/4/16 shots × 5 seeds + 4 ablations (following the frozen [`PROTOCOL.md`](PROTOCOL.md)), and archives `results/` to Google Drive / browser download.

### Regenerate Figures & LaTeX Tables
```bash
python scripts/generate_plots.py --results-dir results --output-dir paper/figures --tables-dir paper/tables
```

### Live Demo & Presentation
```bash
python demo/app.py --port 7860
# Opens interactive local demo at http://127.0.0.1:7860
```
- **Presentation slides:** [`slides/presentation.tex`](slides/presentation.tex) / [`slides/presentation.pdf`](slides/presentation.pdf) (16:9 Beamer, 12 slides).
- **Research paper (Springer LNCS, 11 pages):** [`paper/main.tex`](paper/main.tex) / [`paper/main.pdf`](paper/main.pdf) — upload `paper/main.tex`, `paper/refs.bib`, `paper/figures/`, and `paper/tables/` into the official Overleaf LNCS template and share with `aytugonan@gmail.com`.

## Generative AI Disclosure
Anthropic Claude and Google Antigravity coding-agent tools assisted with implementation, unit testing, literature organization, and manuscript/slide editing under the authors' direction. All experimental numbers originate from actual 5-seed Colab T4 runs recorded in `results/`, all 22 references in `paper/refs.bib` were verified against Crossref, publisher, or arXiv metadata, and the authors take full responsibility for all content.
