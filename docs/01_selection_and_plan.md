# Prize-Money Competition Selection & Execution Plan: Name That LLM

## 1. Active Cash-Prize Competition Comparison Matrix

All candidates below are active as of December 28, 2026 (excluding already-completed competitions: `mesogeos-plus-one`, `novartis-breastcancer`, `squares-in-squares`).

| Competition | Platform | Prize Pool | Deadlines | Domain / Course Relevance | Data & Submission Format | CPU / End-to-End Feasibility | Verdict |
|---|---|---|---|---|---|---|---|
| **Name That LLM** (`name-that-llm`) | Kaggle (Featured) | **$50,000** ($5k x top 10) | Entry: **Jan 6, 2027**<br>Final: **Jan 14, 2027** | **10/10 — NLP, LLM Authorship Attribution, AI Provenance & Stylometry** across 18 frontier LLMs (6 labs). Rounds out portfolio alongside geospatial ML, healthcare ML, and combinatorial optimization. | 2.14 MB (`train.csv`: 2,699 passages / 150 prompts; hidden test: ~4,000 passages). Code Competition notebook writing `submission.parquet` (internet disabled, <= 9h CPU/GPU). | **High.** Fast local training & CV on 8-vCPU / 15 GiB RAM box; self-contained offline notebook runs in minutes on Kaggle CPU. | **SELECTED** |
| **Santa 2026** (`santa-2026`) | Kaggle (Featured) | $50,000 | Final: Jan 28, 2027 | 8.5/10 — Combinatorial optimization / program synthesis (shortest 4-op arithmetic chains, 48 registers). | 21.4 MB (`puzzles.csv`, `practice_puzzles.csv`, `sample_submission.csv`). Direct CSV upload (`id,program`). | High (100% CPU-native, exact local replay). | Strong backup, but overlaps with `squares-in-squares` (just completed combinatorial optimization). |
| **Google Verifiable Quantum Circuit Compilation** (`google-verifiable-quantum-circuit-compilation`) | Kaggle (Featured) | $150,000 | Final: Jan 20, 2027 | 8/10 — Quantum AI / CS compiler optimization (fusion `invsqrt`, DQI Reed-Solomon, FeMoCo QROM). | Large binary `.kmb` circuit files + `kickmix.so`. | Moderate-Low for rapid turnaround; steep 3-benchmark domain ramp-up. | Deferred |
| **NFL Big Data Bowl 2027** (`nfl-big-data-bowl-2027`) | Kaggle (Featured) | $100,000 | Final: Jan 6, 2027 | 6.5/10 — Sports analytics tracking data. | >2.3 GB tracking CSVs; rubric/analytics-heavy. | Lower fit for rapid authentic ML submission. | Rejected |
| **PetFinder AI Fur Good** (`petfinder-ai-fur-good`) | Kaggle (Research) | $50,000 | Final: Feb 28, 2027 | 6/10 — Applied AI/rubric project. | Requires rubric-judged writeup & YouTube video. | Not an automated leaderboard ML pipeline. | Rejected |
| **Where the Wild Features Are** | DrivenData | $50,000 | Final: Jan 19, 2027 | 8/10 — Speech/audio ML for literacy screening. | External K-12 AI Infrastructure Platform; separate registration & large audio files. | Lower CLI/automation feasibility than Kaggle. | Rejected |
| **AI & Social Science Prediction League** | DrivenData | $500,000 | 1 year left | 7/10 — Multi-round RCT forecasting. | Multi-round forecasting over a year. | Not a single-turn verifiable ML benchmark. | Rejected |

---

## 2. Why `name-that-llm` Was Chosen

1. **Direct MSAI / Applied AI & NLP Relevance:** Authorship attribution across 18 frontier LLMs (OpenAI, Google, Anthropic, Qwen, ZAI, Moonshot AI) is a flagship modern NLP / AI forensics problem directly relevant to synthetic data auditing and benchmark contamination detection.
2. **Portfolio Complementarity:** Alongside geospatial wildfire ML (`mesogeos-plus-one`), oncology tabular ML (`novartis-breastcancer`), and combinatorial packing optimization (`squares-in-squares`), `name-that-llm` adds a genuine **NLP / LLM Forensics** pillar.
3. **Clean, Rigorous Engineering Scope:** At 2.14 MB (`2,699` labeled passages across `150` prompts), we can run strict prompt-grouped cross-validation, rich original feature engineering, calibrated multi-family ensembling, and metric-specific post-processing locally on CPU, then package the exact same deterministic pipeline as an offline Kaggle Notebook producing `submission.parquet`.

---

## 3. Exact Problem Specification

- **Task:** 18-class text authorship attribution on short self-contained passages (40–250 words) across unseen prompts.
- **Candidate Models (18 valid labels):**
  - **OpenAI:** `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`
  - **Google:** `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`
  - **Anthropic:** `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`
  - **Qwen:** `qwen3.8-max`
  - **ZAI:** `glm-5.3`, `glm-5.3-flash`
  - **Moonshot AI:** `kimi-k3`
- **Evaluation Metric:** **Balanced Accuracy** (macro-averaged per-class recall):
  $$\text{Balanced Accuracy} = \frac{1}{18} \sum_{k=1}^{18} \frac{|\{i : y_i = k \wedge \hat{y}_i = k\}|}{|\{i : y_i = k\}|}$$
  Test class frequencies are unequal and differ between public and private leaderboards.
- **Data Files:**
  - `train.csv` (`id`, `prompt_id`, `text`, `model`) — 2,699 rows, 150 prompts.
  - `test.csv` (`id`, `text`) — 3 interactive rows; ~4,000 hidden test rows from unseen prompts.
  - `sample_submission.parquet` (`id`, `model`).
- **Submission Format:** Kaggle Code Competition Notebook (internet disabled, <= 9h runtime) reading `/kaggle/input/competitions/name-that-llm/test.csv` and writing `submission.parquet` with exact columns `id,model`, no nulls, no duplicate IDs, and only valid labels from the 18-class list.

---

## 4. Original Validation & Modeling Plan

### A. Leak-Free Validation Strategy
- **StratifiedGroupKFold (5 folds) grouped by `prompt_id`** (or GroupKFold verified for balanced class coverage per fold), because test passages come from **unseen prompts**.
- **Critical Leakage Guard:** All TF-IDF vectorizers, SVD projections, scalers, target encoders, and class-prior multipliers are fit strictly inside each training fold.
- **Primary Metric:** Out-of-fold (OOF) **Balanced Accuracy** + per-lab and per-model confusion diagnostics (especially intra-family pairs like `claude-opus-4-6` vs `4-8` vs `5`, `gemini-3.6/3.7/3.8-flash`, and `gpt-5.6-luna/sol/terra`).

### B. Iterative Original Modeling Hypotheses
1. **Baseline (Iteration 0):** Word + character n-gram TF-IDF (sublinear TF, `char_wb` 3–5 + word 1–2) + class-balanced L2-regularized Logistic Regression.
2. **Iteration 1 — Multi-View Stylometry & Discourse Fingerprints:**
   - Dedicated **structural & typographic stylometry** features engineered from scratch: punctuation profile (em-dash `—`, en-dash `–`, curly vs straight quotes, semicolons, colons, parentheticals, ellipses), sentence length distribution (mean/std/skew/burstiness), paragraph & markdown structure (bullet styles, bold/italic markers, code ticks, line breaks), lexical richness (type-token ratio, hapax legomena ratio, Zipf/word-length profile), function-word & discourse-marker frequencies ("however", "moreover", "crucially", "notably", hedging/hedged-transition phrases), and character-level Shannon entropy & compression-ratio proxies.
   - Multi-view TF-IDF combining raw-case character n-grams (`char` 2–6, preserving capitalization and punctuation boundaries), word-boundary char n-grams (`char_wb` 3–5), and case-sensitive + case-insensitive word/punctuation n-grams (1–3).
3. **Iteration 2 — Diverse Model Families & Hierarchical Lab/Model Structure:**
   - Diverse linear & kernel-like text models: L2 Logistic Regression, Calibrated LinearSVC, Ridge/SGD log-loss, and Complement Naive Bayes (log-odds features).
   - Non-linear tabular models (LightGBM / CatBoost / MLP) trained on engineered stylometry + out-of-fold linear meta-probabilities + truncated SVD components.
   - **Hierarchical Lab -> Model Signal:** Explicitly test whether auxiliary 6-lab probability features (OpenAI, Google, Anthropic, Qwen, ZAI, Moonshot AI) improve fine-grained intra-family separation.
4. **Iteration 3 — Metric-Aligned Post-Processing for Balanced Accuracy:**
   - Under Balanced Accuracy with unequal test class priors, Bayes-optimal decoding maximizes $w_k \cdot P(y=k \mid x)$ (equivalent to class-prior reweighting / logit bias tuning).
   - Optimize per-class logit offsets via nested out-of-fold coordinate ascent (regularized toward 0 to prevent overfitting) and verify strict OOF Balanced Accuracy gain before keeping.

### C. Packaging & Submission
- Self-contained training + inference pipeline in `src/` plus an offline-ready Kaggle submission notebook (`notebooks/name_that_llm_submission.ipynb`).
- Push via `kaggle kernels push` once rules are accepted, verify execution and `submission.parquet` schema, and push the privacy-scrubbed repository to `coursegit24/kaggle-name-that-llm`.
