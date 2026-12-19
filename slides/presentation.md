---
marp: true
theme: default
paginate: true
size: 16:9
title: Adapting CLIP/SigLIP to a New Domain with a Few Examples
style: |
  section { font-size: 24px; }
  h1 { font-size: 38px; }
  h2 { font-size: 30px; }
  table { font-size: 19px; }
  .small { font-size: 17px; color: #555; }
  .hl { color: #c0501f; font-weight: 600; }
---

<!-- Numbers on every slide come from results/ (git commit 93a9534, 5 seeds:
42/123/456/789/1024, Colab T4). Sources are given in the small footers.
Speaker split: ihsanyagiz = slides 1-4 + live demo, Arda Beri (300206011) = slides 5-8, Efran Efe Akbuga (300206004) = slides 9-12. -->

# Adapting CLIP / SigLIP to a New Domain with a Few Examples

## An honest 5-seed benchmark of zero-shot, linear probing and lightweight adapters

CENG 463 Machine Learning - Term Project (C1)
ihsanyagiz &middot; Arda Beri (300206011) &middot; Efran Efe Akbuga (300206004)

<span class="small">Reference: ProLIP - "CLIP's Visual Embedding Projector is a Few-shot Cornucopia" (arXiv:2410.05270)</span>

<!--
Speaker: ihsanyagiz (~40 s)
- Introduce the team and the topic: adapting a frozen vision-language model to a new domain when we only have 1, 4 or 16 labelled images per class.
- Our reference paper is ProLIP, which fine-tunes only the visual embedding projector.
- One-sentence spoiler: ProLIP is the best or tied-best method on CLIP, but this advantage does NOT carry over to SigLIP - and we will show why only part of that is explained by its regulariser.
-->

---

## Motivation and research question

- Foundation VLMs (CLIP, SigLIP) classify **zero-shot** from text prompts, but accuracy drops on **out-of-domain** data (satellite images, textures, fine-grained flowers).
- Labelling is expensive: we often have only **K = 1, 4, 16 images per class**.
- Many cheap adaptation methods exist - which one should a practitioner use?

> **RQ:** With K in {1, 4, 16}, how do zero-shot, linear probing and lightweight adaptation methods **rank** on EuroSAT, DTD and Flowers102 - and does the ranking hold across **two backbones** (CLIP ViT-B/16, SigLIP ViT-B/16)?

<!--
Speaker: ihsanyagiz (~50 s)
- Zero-shot CLIP is impressive on ImageNet-like data but weaker on remote sensing (EuroSAT) or texture (DTD) domains.
- The practical question is not "which method has the best number in one paper", but "which method ranks first reliably, with variance and significance taken into account".
- The second backbone is the key design choice: it tests whether a method's success is general or tied to CLIP's architecture.
-->

---

## Methods compared (backbone always frozen)

| Method | What is trained | Trainable params (CLIP / SigLIP) |
|---|---|---|
| Zero-Shot | nothing (prompt-ensembled text prototypes) | 0 / 0 |
| Linear Probe | logistic regression on image features | 5.1K-52K / 7.7K-78K |
| Tip-Adapter | nothing (cache of few-shot features) | 0 / 0 |
| Tip-Adapter-F | cache keys fine-tuned | 5K-835K / 7.7K-1.25M |
| CLIP-Adapter | residual bottleneck MLP | 131K / 295K |
| **ProLIP** | **visual projector W** + penalty λ‖W - W₀‖²<sub>F</sub> | **393K / 2.36M** |

- CLIP projector: linear, z = h W (768 x 512).
- SigLIP "projector": the **MAP-head MLP fc2** with a residual, z = r + h W + b (3072 x 768 + bias).

<span class="small">Params from results/main_summary.csv (ranges depend on #classes and K).</span>

<!--
Speaker: ihsanyagiz (~60 s)
- All methods work on cached features from the frozen backbone - so training takes seconds on a T4.
- ProLIP fine-tunes the matrix that maps visual features into the joint space and regularises it towards the pre-trained value W0.
- Important for later: on CLIP this matrix is a clean linear projection. SigLIP has no such matrix; the closest analogue is fc2 of the attention-pooling MLP, which sits inside a residual block. That is 2.36M parameters, six times CLIP's 393K.
-->

---

## Protocol: designed to avoid optimistic numbers

- **Datasets:** EuroSAT (10 cls, fixed 30% hold-out test), DTD (47 cls), Flowers102 (102 cls, official test).
- **18 configurations** = 2 backbones x 3 datasets x K in {1, 4, 16}; **5 seeds** each -> 540 runs.
- **All hyper-parameters** (C, α/β, residual ratio, lr, λ) selected on a **validation split only** - the test set is never used for selection.
- **Statistics:**
  - per seed: **McNemar** test ProLIP vs each baseline, **Holm**-corrected;
  - across configs: **Wilcoxon signed-rank** on the 18 paired means (Holm);
  - reported: mean ± std and 95% t-CI over seeds.

<span class="small">results/run_metadata.json, results/significance_summary.csv, results/global_wilcoxon.csv</span>

<!--
Speaker: ihsanyagiz (~60 s)
- Few-shot results are notoriously noisy: one lucky seed can change the ranking. Hence 5 seeds and paired tests.
- A "win" in our tables means: significant on all 5 seeds after Holm correction - a deliberately strict criterion.
- We also keep timings and parameter counts so the ranking can be read as an accuracy/cost trade-off.
- Hand-over to Arda Beri (300206011) for the results.
-->

---

## Headline: every method beats zero-shot - but the winner depends on the backbone

| Mean top-1 over 9 configs (%) | Zero-Shot | Lin. Probe | Tip | Tip-F | CLIP-Ad. | **ProLIP** |
|---|---|---|---|---|---|---|
| CLIP ViT-B/16 | 57.06 | 70.64 | 71.27 | 74.02 | 75.59 | <span class="hl">76.99</span> |
| SigLIP ViT-B/16 | 64.89 | 76.83 | 78.01 | 79.23 | <span class="hl">82.09</span> | 80.46 |

- ProLIP beats zero-shot in **18/18** configurations (Wilcoxon, Holm p = 3.8e-5).
- Caveat on "always beats zero-shot": at **K = 1, Linear Probe is below zero-shot on DTD** for both backbones (34.85 vs 44.73 CLIP; 43.63 vs 64.79 SigLIP).

![w:560](../paper/figures/fig_shot_scaling.png)

<span class="small">results/main_summary.csv; results/global_wilcoxon.csv</span>

<!--
Speaker: Arda Beri (300206011) (~70 s)
- Read the table row by row: on CLIP ProLIP has the best average, on SigLIP CLIP-Adapter does, and ProLIP falls to second.
- Adaptation helps a lot: +17.7 pp mean over zero-shot for ProLIP across all 18 configs.
- But one-shot linear probing is a trap on DTD: with 47 classes and one image each, logistic regression throws away the text prior and is worse than zero-shot.
- The figure shows accuracy vs K for every method; the gaps shrink as K grows.
-->

---

## CLIP: ProLIP 1st in 7/9; never significantly worse under the all-seeds rule

- ProLIP is **ranked 1st in 7/9** CLIP configurations.
- The 2 exceptions are **not significant** losses:
  - EuroSAT K=1: 66.20 vs CLIP-Adapter 66.61 (seed-level outcomes split 3 vs 2).
  - Flowers102 K=16: 95.79 vs Linear Probe 96.45 (Holm max p = 1.0).
- On CLIP, ProLIP is **never** significantly worse (5/5 seeds) than any baseline.
- 5/5-seed significant ProLIP wins on CLIP: vs Tip-Adapter 7/9, vs Tip-F 6/9, vs Linear Probe 4/9, vs CLIP-Adapter 2/9.

![w:520](../paper/figures/fig_shot_scaling_clip.png)

<span class="small">results/main_summary.csv; results/significance_summary.csv</span>

<!--
Speaker: Arda Beri (300206011) (~60 s)
- This reproduces the qualitative claim of the ProLIP paper on CLIP: tuning the projector with a small penalty is a strong, cheap few-shot learner.
- Note the wording: "1st in 7/9; never significantly worse under the all-seeds rule". Against CLIP-Adapter the advantage is small (e.g. +0.99 pp at EuroSAT K=16) and significant on all seeds in only 2 of 9 configs.
-->

---

## SigLIP: the advantage does not transfer

- ProLIP is **1st in only 1/9** SigLIP configurations (DTD K=1: 69.45%).
- Baselines are **significantly better on all 5 seeds** in 6 cases:
  - Linear Probe at EuroSAT K=4 (-5.34 pp) and K=16 (-3.81 pp);
  - CLIP-Adapter at Flowers102 K=1/4/16 (-1.69 / -1.23 / -1.07 pp);
  - Tip-Adapter-F at Flowers102 K=16 (-1.14 pp).
- Pooled over both backbones ProLIP vs CLIP-Adapter is a **9 / 9 tie** (Wilcoxon p = 0.83): the pooled view hides the backbone split.

![w:520](../paper/figures/fig_backbone_comparison.png)

<span class="small">results/significance_summary.csv; results/global_wilcoxon.csv</span>

<!--
Speaker: Arda Beri (300206011) (~70 s)
- This is our central finding and the reason we added a second backbone.
- The red cells are real: these are 5-out-of-5-seed significant losses after Holm correction, not noise.
- If we had only reported pooled numbers, we would conclude "ProLIP ties CLIP-Adapter" - true on average, but misleading for both backbones.
-->

---

## Global statistics over 18 configurations (ProLIP vs X)

| vs | Wins / Losses | Mean Δ (pp) | Wilcoxon p (Holm) |
|---|---|---|---|
| Zero-Shot | 18 / 0 | +17.74 | 3.8e-5 |
| Tip-Adapter | 16 / 2 | +4.08 | 3.1e-4 |
| Tip-Adapter-F | 13 / 5 | +2.10 | 0.012 |
| Linear Probe | 13 / 5 | +4.99 | 0.042 |
| CLIP-Adapter | 9 / 9 | -0.12 | 0.83 |

**Answer to the RQ (ranking by mean over all 18 configs):** CLIP-Adapter 78.84 ≈ ProLIP 78.72 > Tip-Adapter-F 76.62 > Tip-Adapter 74.64 ≈ Linear Probe 73.73 (weak at K=1, strong at K=16) >> Zero-Shot 60.98 - with ProLIP on top for CLIP and CLIP-Adapter on top for SigLIP.

<span class="small">results/global_wilcoxon.csv</span>

<!--
Speaker: Arda Beri (300206011) (~50 s)
- Every comparison except CLIP-Adapter survives Holm correction at 5%. Only ProLIP-vs-X pairs were tested; the order among the baselines is by mean accuracy only.
- Linear probe's mean deficit (+4.99 pp in ProLIP's favour) is driven by the 1-shot settings; at K=16 linear probing is competitive or better.
- Hand-over to Efran Efe Akbuga (300206004): why does SigLIP behave differently?
-->

---

## Why? The λ penalty explains only part of the SigLIP gap

ProLIP re-run at K=16 with λ = 0 added to the grid (still selected on validation). SigLIP picks **λ = 0 on all 5 seeds** of every dataset.

| SigLIP, K=16 | Main ProLIP (λ ≥ 0.01) | Val-selected (λ = 0) | Best baseline | Gap closed |
|---|---|---|---|---|
| EuroSAT | 82.95 | 84.41 | 86.76 (LP) | 38% |
| DTD | 78.89 | 80.37 | 80.57 (CLIP-Ad.) | 88% |
| Flowers102 | 97.70 | 98.27 | 98.94 (LP) | 46% |

- Without any penalty SigLIP's fc2 moves far: ‖ΔW‖<sub>F</sub> = 5.6-7.8 vs 1.2-2.2 for CLIP (λ = 0, K=16).
- Even unpenalised, ProLIP **stays below** the best baseline on all three -> the rest of the gap is architectural (MAP-MLP fc2 inside a residual is not a projection head).

![w:430](../paper/figures/fig_prolip_lambda.png)

<span class="small">results/ablations/prolip_lambda_ablation.csv; results/ablations/error_analysis.json</span>

<!--
Speaker: Efran Efe Akbuga (300206004) (~80 s)
- Hypothesis 1: the penalty towards W0 is too strong for SigLIP. Test: allow lambda = 0. Validation indeed picks lambda = 0 for SigLIP everywhere, and accuracy goes up.
- But it closes only 38% / 88% / 46% of the gap - ProLIP is still behind on all three datasets.
- Hypothesis 2 (supported, not proven): SigLIP's "projector" is a hidden MLP layer inside a residual block; tuning it is not the same operation as tuning CLIP's final linear projection, so the ProLIP recipe does not transfer directly.
- Honest scope: this ablation is descriptive; we did not try other SigLIP layers.
-->

---

## Error analysis: what does adaptation fix?

Top-10 zero-shot confusions (K=16, rates over 5 seeds): **10/10 improved in all 6 backbone x dataset settings**.

| Setting | Confusion (true -> predicted) | Zero-shot | ProLIP |
|---|---|---|---|
| CLIP EuroSAT | lake or sea -> highway or road | 66.8% | 0.13% |
| CLIP DTD | banded -> striped | 90.0% | 5.5% |
| CLIP Flowers102 | hard-leaved pocket orchid -> moon orchid | 100% | 0.5% |
| SigLIP EuroSAT | annual crop land -> highway or road | 57.2% | 2.9% |

New, smaller confusions appear between **visually close** classes, e.g. brushland -> permanent crop land (7.4%, CLIP EuroSAT), banded -> lined (36.0%, SigLIP DTD).

![w:420](../paper/figures/fig_confusion_eurosat_clip.png)

<span class="small">results/ablations/error_analysis.json</span>

<!--
Speaker: Efran Efe Akbuga (300206004) (~60 s)
- Zero-shot errors are mostly prompt/semantic failures: "lake or sea" text is closer to "highway" for blurry 64x64 satellite tiles.
- A handful of labelled images per class removes these almost completely.
- What remains are genuinely ambiguous pairs (crop types, banded vs lined textures) - these are label-granularity problems, not projector problems.
-->

---

## Cost: accuracy vs trainable parameters and time

- Tip-Adapter: **0 trainable params**, ~0.02 s on average - the cheapest real improvement over zero-shot.
- ProLIP on CLIP: 393K params, **~0.6 s** training per run on cached features (T4), best CLIP accuracy.
- ProLIP on SigLIP: 2.36M params (6x more), ~0.9-1.9 s, yet not the best -> worse trade-off.
- Linear Probe: few params but the slowest fit here (~3 s mean, solver + C search).

![w:560](../paper/figures/fig_efficiency_tradeoff.png)

**Live demo:** `python demo/app.py` -> results explorer, λ ablation, live zero-shot.

<span class="small">train_time_sec / trainable_params columns of results/main_summary.csv</span>

<!--
Speaker: Efran Efe Akbuga (300206004) (~40 s) + ihsanyagiz runs the demo (~2 min)
- All methods are cheap because the backbone is frozen and features are cached; differences are seconds, not hours.
- DEMO (ihsanyagiz): Tab 1 - switch CLIP -> SigLIP on EuroSAT K=16 and show the badges turn from green to red for Linear Probe. Tab 2 - SigLIP lambda curve peaks at 0. Tab 3 - upload an image (CLIP; works offline only with cached weights, otherwise the app shows a message).
-->

---

## Conclusions and limitations

**Findings**
1. Any few-shot adaptation beats zero-shot (ProLIP 18/18), except 1-shot linear probing on DTD.
2. **CLIP:** ProLIP is 1st in 7/9 configs and never significantly worse than any baseline under the all-seeds rule.
3. **SigLIP:** ProLIP does not transfer directly - CLIP-Adapter / Linear Probe win; 6 baseline wins are 5/5-seed significant.
4. Removing the penalty (λ = 0) closes only **38-88%** of the SigLIP gap; the remainder points to the **MAP-MLP fc2** not being a true projection head.

**Limitations:** two ViT-B/16 backbones, three datasets, frozen features, one projector choice for SigLIP, λ ablation is descriptive (single lr).

**Take-away:** report per-backbone, per-seed significance - a pooled average would have called this a tie.

<span class="small">Code, results and demo: repository README; paper in Springer LNCS format.</span>

<!--
Speaker: Efran Efe Akbuga (300206004) (~60 s), then all three take questions
- Re-state the four findings in one breath each.
- Limitations honestly: we cannot claim the result holds for larger backbones or other SigLIP layers.
- Final message: the method ranking is backbone-dependent; evaluation protocol matters as much as the method.
-->
