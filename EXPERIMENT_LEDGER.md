# Experiment Ledger: Name That LLM

Metric: **Balanced Accuracy** (18 LLM classes).
Validation: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `prompt_id`, so no prompt appears in both the training and validation side of any fold (the hidden test passages come from unseen prompts). Leakage check passed.
Training data: 2,699 passages, 150 prompts, 18 classes (149-150 passages per class).

All scores below are out-of-fold (OOF) predictions on the locked folds in `results/cv_folds.npy`. Stages 0-2 were computed once and reused from checkpoints (`ckpt_s0.npz`, `ckpt_s1.npz`, `ckpt_s2.npz`).

## CV progression

| Stage | Description | OOF Balanced Accuracy | Per-fold |
|---|---|---:|---|
| 0 Baseline | Word TF-IDF (1-2) + LogisticRegression(C=4) | 0.27891 | 0.27241, 0.28148, 0.27407, 0.27963, 0.28704 |
| 1 Multi-view | Word 1-3, case-preserved word 1-2, char_wb 2-5, char 2-6 TF-IDF + LogisticRegression(C=4) | 0.30856 | 0.30562, 0.32222, 0.30185, 0.30000, 0.31296 |
| 2 + stylometry | Stage 1 + 125 original stylometry/discourse features (standardised, weight 0.35) + LogisticRegression(C=4) | 0.34080 | 0.32056, 0.37593, 0.35556, 0.32593, 0.32593 |
| Ablation | 125 stylometry/discourse features alone + LogisticRegression(C=1) | 0.30673 | 0.28161, 0.32593, 0.31667, 0.31481, 0.29444 |
| 3 Ensemble (uniform) | Uniform probability average of the six families | 0.33857 | 0.33346, 0.37037, 0.33519, 0.31481, 0.33889 |
| 3 Ensemble + class bias | Nested weights + per-class log-probability bias (reg 0.002) | 0.35040 | 0.31865, 0.37407, 0.36481, 0.34630, 0.34815 |
| **3 Final** | **Nested weights/mode only (no class bias)** | **0.35744** | 0.34828, 0.38333, 0.35741, 0.34444, 0.35370 |

Final nested ensemble: **+0.07853** over the Stage 0 baseline and **+0.01664** over Stage 2.

## Stage 3 model families (single-model OOF Balanced Accuracy)

| Family | Features | OOF Balanced Accuracy |
|---|---|---:|
| LogisticRegression (C=4), reused from Stage 2 | multi-view TF-IDF + stylometry | 0.34080 |
| SGDClassifier (log loss) | multi-view TF-IDF + stylometry | 0.32376 |
| ComplementNB (alpha=0.3) | non-negative multi-view TF-IDF block only | 0.24668 |
| LinearSVC (C=0.5), softmax over decision margins | multi-view TF-IDF + stylometry | 0.34374 |
| LightGBM (400 trees, 15 leaves) | TruncatedSVD(100) + stylometry | 0.29968 |
| MLPClassifier (256 hidden, early stopping) | TruncatedSVD(100) + stylometry | 0.29413 |

## Nested ensemble and calibration protocol

- For each outer fold, the blend mode (probability average or log-probability average) and blend weights (6 single-model vertices, the uniform blend, and 300 Dirichlet draws) are chosen by OOF Balanced Accuracy on the **other four folds only**, then applied to the held-out fold.
- Class-bias calibration (coordinate ascent on additive per-class log-probability offsets, i.e. class-prior scaling) was evaluated the same nested way. It did **not** help on held-out folds:

| Bias L2 regularisation | Nested OOF Balanced Accuracy |
|---|---:|
| 0.0 | 0.34931 |
| 0.002 | 0.35040 |
| 0.01 | 0.35226 |
| 0.03 | 0.35043 |
| 0.1 | 0.35411 |
| 0.3 | 0.35819 |
| 1.0 | 0.35744 |
| no bias | 0.35744 |

- Selecting the regularisation (including "no bias") per outer fold with an inner leave-one-fold-out loop scored 0.35523.
- Conclusion: the inner folds favour biases that do not transfer to unseen prompts, so the final rule uses nested blend weights without class bias.

## Deployment rule used for the submission

- Mode: log-probability blend.
- Weights fitted on the full OOF predictions (test-time inference only): lr 0.1640, sgd_log 0.0049, cnb 0.2483, linsvc 0.4807, lgbm 0.0048, mlp 0.0974.
- Class bias: none.
- Full-OOF tuned score (optimistic, not a CV estimate): 0.36338. The honest CV estimate is the nested 0.35744.

## Notes

- An early Stage 3 attempt failed because ComplementNB received the signed, standardised stylometry block; it now receives only the non-negative TF-IDF block.
- The five Stage 3 outer folds were run in parallel (about 130 s wall time).
- Diagnostics: `results/confusion_matrix_stage3.csv`, `results/per_class_report_stage3.csv` (from the calibrated variant), `results/oof_predictions.csv`.
