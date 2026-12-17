# Frozen Experimental Protocol — CENG 463 Term Project (C1)

> **Status: FROZEN before any test-set result was inspected.**
> Any later deviation must be added to the *Deviations log* at the end of this file (date, reason,
> affected outputs) and reported in the paper. Every output row carries the `git_commit` of the code
> that produced it, so results can be traced back to the exact version of this protocol.

**Research question.** Given 1, 4 or 16 labelled images per class, how do zero-shot, linear probing and
lightweight adaptation methods rank on EuroSAT, DTD and Flowers102, for CLIP and SigLIP backbones?
Reference method: ProLIP (*CLIP's Visual Embedding Projector is a Few-shot Cornucopia*, arXiv:2410.05270).

---

## 1. Backbones (frozen, features cached once)

| Key | open_clip arch / weights | Adapted projector | Projection |
|---|---|---|---|
| `clip_vit_b16` | `ViT-B-16` / `openai` (QuickGELU) | `linear_proj` | $z = hW_0$ |
| `siglip_vit_b16` | `ViT-B-16-SigLIP` / `webli` | `map_mlp_fc2` | $z = r + hW_0 + b_0$ |

* Backbones are never fine-tuned. `scripts/extract_features.py` caches, for every image, the
  pre-projection feature `pre` ($h$), the projected feature `post` ($z$), (SigLIP) the residual `r`,
  the text prototypes `text`, and the projector (`W0`, `b0`, raw `logit_scale`, `logit_bias`).
* All methods use the same classification head,
  `ZeroShotClassifier.head_from_projector(cache["projector"])` (real CLIP scale ≈ 100;
  SigLIP scale ≈ 110 plus its scalar bias).
* Cache integrity is checked (notebook cell 4b) **before** any experiment: file size, shapes,
  NaN/Inf count = 0, sample/test/class counts.

## 2. Datasets and test sets (fixed, seed-independent)

| Dataset | Classes | Pool (train+val+test) | Test set |
|---|---|---|---|
| EuroSAT (RGB) | 10 | 27 000 | **stratified 30 % hold-out drawn once with seed = 0** (8 100 images) |
| DTD (partition 1) | 47 | 5 640 | official test split (1 880) |
| Flowers102 | 102 | 8 189 | official test split (6 149) |

* **EuroSAT note:** EuroSAT has no official split. Our 30 % hold-out (seed 0, identical for every
  experiment seed and shot) is therefore **not the CoOp split**; EuroSAT numbers are **not directly
  comparable** to numbers reported with the CoOp/ProLIP splits. The paper states this explicitly.
* The test indices are stored in every cache (`test_indices`) and never change across seeds/shots.

## 3. Few-shot sampling and seeds

* Shots $K \in \{1, 4, 16\}$.
* **Seeds: `[42, 123, 456, 789, 1024]` (5 seeds)** for every `(model, dataset, shot)` —
  main experiments and all ablations (`configs/default.yaml`, script defaults, Colab notebook).
* Per seed, `make_few_shot_splits` draws $K$ train and `min(K, 4)` validation images per class
  from the non-test pool (disjoint from each other and from the test set).
* Grid size: 2 models × 3 datasets × 3 shots = **18 configurations**, × 5 seeds = 90 runs per method.

## 4. Methods and validation-only model selection

**Every hyperparameter and every model-selection decision uses the validation split only. Test
features are used exclusively for the final evaluation of the already-selected model.** Ties are
broken by grid order (first best).

| Method | Trainable | Validation grid / fixed settings |
|---|---|---|
| Zero-shot | – | prompt-ensembled text prototypes, no training |
| Linear probe | logistic regression on `post` | `C ∈ {1e-3, 1e-2, 1e-1, 1, 10, 100, 1000}` (L-BFGS, max_iter 5000) |
| Tip-Adapter | – (training-free cache) | `α ∈ {0.1, 0.5, 1, 3, 10, 30}`, `β ∈ {0.5, 1, 2, 3, 5.5, 7, 10}` |
| Tip-Adapter-F | cache keys | same α/β grid; 20 epochs, lr 1e-3, batch 256 |
| CLIP-Adapter | bottleneck MLP (reduction 4) | residual ratio `∈ {0.2, 0.4, 0.6, 0.8}`, lr `∈ {1e-3, 1e-4}`; 50 epochs, batch 32 |
| **ProLIP** | projector `W` (+ `b` for SigLIP), init. `W0` | `λ ∈ {0.01, 0.1, 1, 10, 50}`, lr `∈ {1e-4, 5e-4, 1e-3}`; 300 epochs full batch, AdamW, CE loss, penalty $\lambda\lVert W-W_0\rVert_F^2$ |

* **CLIP-Adapter L2 normalisation (deliberate design choice):** the visual feature $z$ is
  L2-normalised *before* entering the adapter, $z' = \alpha A(\hat z) + (1-\alpha)\hat z$ with
  $\hat z = z/\lVert z\rVert$, and $z'$ is normalised again before the cosine head. Rationale: CLIP
  and SigLIP `post` features have very different norms; normalising first puts both backbones on the
  same scale so that one residual-ratio / learning-rate grid is meaningful for both, and makes the
  residual mix $\alpha$ interpretable (both summands live on the unit sphere scale). Residual ratio 0
  reduces exactly to zero-shot (verified by a unit test).

## 5. Metrics and reporting

* Primary metric: top-1 test accuracy; also macro-F1/precision/recall, train time, search time
  (whole validation sweep), inference ms/sample, trainable parameters.
* **Main table:** mean ± sample std (ddof = 1) over the 5 seeds (`main_summary.csv`, `*_mean`,
  `*_std`).
* **Appendix table:** 95 % Student-t confidence interval half-widths, $t_{0.975,4}\cdot s/\sqrt5$
  (`*_ci95`).

## 6. Statistical testing (decided in advance)

1. **Primary, per seed — McNemar test** (`significance.csv`): ProLIP vs every other method on the
   identical test set of each `(model, dataset, shot, seed)`; exact binomial if < 25 discordant
   pairs, else χ² with continuity correction.
2. **Multiplicity — Holm-Bonferroni** (`p_holm`): the family is the set of 5 comparisons
   (ProLIP vs the 5 baselines) within one `(model, dataset, shot, seed)`; FWER level α = 0.05.
3. **All-seeds rule** (`significance_summary.csv`): a difference between ProLIP and a baseline in a
   `(model, dataset, shot)` configuration is claimed significant **only if `p_holm < 0.05` on all 5
   seeds** (`all_seeds_sig = True`, `n_seeds_sig = 5`). A claim that ProLIP is *better* additionally
   requires higher ProLIP accuracy on every seed (`all_seeds_sig_prolip_better`). Partial results
   (`n_seeds_sig < 5`) are reported as such, never as significant.
4. **Secondary, across configurations — global Wilcoxon** (`global_wilcoxon.csv`): seed-mean top-1
   accuracy of ProLIP vs each baseline, paired over the **18** `(model × dataset × shot)`
   configurations; Wilcoxon signed-rank (two-sided) + paired t-test, with `n_configs`, `mean_diff`,
   wins/losses/ties, and `wilcoxon_p_holm` (Holm over the 5 baselines).

## 7. Ablations, sensitivity and error analysis (`scripts/run_ablations.py`)

* **ProLIP λ ablation:** `λ ∈ {0, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100}` (`λ = 0` = no proximity
  penalty) with a **fixed `lr = 1e-4`** and 300 epochs, all shots, 5 seeds. Recorded per run:
  train/val/test accuracy, test macro-F1, $\lVert W - W_0\rVert_F$ and **`final_train_loss`** (last-epoch
  training loss) to check that large-λ runs have converged. Under-converged runs (if any) are
  flagged in the paper, not silently dropped.
* **CLIP-Adapter sensitivity:** residual ratio `∈ {0, 0.2, 0.4, 0.6, 0.8, 1}` (lr 1e-3, 50 epochs),
  K ∈ {4, 16}, 5 seeds.
* **Tip-Adapter sensitivity:** `α ∈ {0.1, 0.5, 1, 3, 10, 30}` × `β ∈ {1, 3, 5.5, 10}`, K ∈ {4, 16}.
* **Error analysis:** zero-shot vs ProLIP (best-validation λ per seed) confusion matrices at K = 16;
  top-10 confused pairs and their change after ProLIP.
* Test metrics are recorded for every grid point for the sensitivity plots but never used to select.

## 8. Execution and provenance

* Colab T4 (`notebooks/run_on_colab.ipynb`), staged: feature extraction → cache integrity check →
  main experiments (`--skip-existing`, 5 seeds) → four separate ablation stages
  (`--only prolip_lambda`, `clip_adapter`, `tip_adapter`, `error_analysis`), each writing to Drive.
* Every CSV row and JSON output contains `git_commit` (`git rev-parse --short HEAD`, `"unknown"`
  outside git); `run_metadata.json` / `ablation_config*.json` record all invocation settings.
* No number in the paper is typed by hand: all come from these output files.

## Deviations log

*(none)*
