# Name That LLM: Multi-View Stylometry Ensemble

Original solution for the Kaggle Featured competition **Name That LLM** (`name-that-llm`): 18-class authorship attribution of short passages to the frontier LLM that wrote them, scored by **Balanced Accuracy**.

## Approach

- **Leak-free validation.** 5-fold `StratifiedGroupKFold` grouped by `prompt_id`, because test passages come from unseen prompts. Vectorizers, scalers, SVD, and ensemble weights are fit only on training folds; blend weights are selected per outer fold on the other folds' out-of-fold predictions.
- **Multi-view TF-IDF.** Word (1-3), case-preserved word (1-2), `char_wb` (2-5) and `char` (2-6) views.
- **125 original stylometry / discourse features.** Typography and punctuation profile (em/en dashes, curly vs straight quotes, ellipses), markdown structure, lexical diversity, word-length profile, sentence-length burstiness, contractions, hedging, discourse markers, and function-word rates. Computed from the response text alone.
- **Diverse model families.** LogisticRegression, SGD log-loss, ComplementNB (non-negative TF-IDF block), LinearSVC with softmax over margins, and LightGBM and MLP on TruncatedSVD(100) + stylometry.
- **Nested log-probability blend.** Class-bias calibration was tested and rejected because every nested calibration variant scored at or below the uncalibrated nested blend.

## Results (out-of-fold Balanced Accuracy)

| Stage | OOF Balanced Accuracy |
|---|---:|
| 0 Word TF-IDF + LogisticRegression | 0.27891 |
| 1 Multi-view TF-IDF + LogisticRegression | 0.30856 |
| 2 Multi-view + stylometry + LogisticRegression | 0.34080 |
| 3 Nested multi-family ensemble (final) | **0.35744** |

See [EXPERIMENT_LEDGER.md](EXPERIMENT_LEDGER.md) for per-fold scores, ablations, and the calibration study, and [docs/01_selection_and_plan.md](docs/01_selection_and_plan.md) for the competition selection rationale.

## Repository layout

```
docs/01_selection_and_plan.md      competition selection and modeling plan
src/features.py                    multi-view TF-IDF and stylometry features
src/cv_experiments.py              folds, Stages 0-2, nested ensemble utilities
src/stage3_ensemble.py             Stage 3 ensemble on the locked folds
src/finalize_ledger.py             nested calibration study and deployment rule
notebooks/name_that_llm_submission.ipynb   self-contained offline submission notebook
results/                           ledger, confusion matrix, per-class report, OOF predictions
```

## Reproduce

```bash
pip install -r requirements.txt
# download the competition data into ./data (after accepting the competition rules)
bash run_reproduce.sh
```

The notebook trains on the full training set on CPU and writes `submission.parquet` with columns `id, model`. Competition data is not redistributed in this repository.
