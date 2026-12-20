# Hindi Named Entity Recognition (NER) on Naamapadam

An end-to-end, reproducible Hindi Named Entity Recognition (NER) research project built on the [ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) (`hi`) dataset using [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (~1.54B parameters).

This repository documents dataset noise analysis, leakage-aware data preparation, BIO-to-JSONL target conversion, zero-shot baseline evaluation, 4-bit QLoRA fine-tuning (historical 20K experiment and ongoing 10K ablation), occurrence-aware NER evaluation, and sentence-level bootstrap confidence intervals under strict train/validation/test separation.

> **Assessment Status:** Phases 1–4 **COMPLETED** | Phase 5 **20K Historical Metrics Recorded / 10K Validation Inference IN PROGRESS** | Phase 6 **36 Real Error Examples Documented; Full-File Counts & Cost PENDING** | Phase 7 **Model & Dataset Repos Public (`HTTP 200`)**

## Project Resources

| Resource | Link | Status |
|---|---|---|
| **GitHub Repository** | [https://github.com/thulasipriya23/Hindi-NER-AI-Research](https://github.com/thulasipriya23/Hindi-NER-AI-Research) | Active |
| **Hugging Face Model (QLoRA Adapter)** | [https://huggingface.co/thulasipriyaa/hindi-ner-qlora](https://huggingface.co/thulasipriyaa/hindi-ner-qlora) | **Verified public (`HTTP 200`)** |
| **Hugging Face Processed Dataset** | [https://huggingface.co/datasets/thulasipriyaa/hindi-ner-processed](https://huggingface.co/datasets/thulasipriyaa/hindi-ner-processed) | **Verified public (`HTTP 200`)** |
| **Final Assessment Report** | [reports/FINAL_REPORT.md](reports/FINAL_REPORT.md) *(PDF export: `python -m src.export_report_pdf` → `reports/Hindi_NER_Final_Assessment_Report.pdf`)* | Draft with verified results |
| **Error Analysis (`36` real examples)** | [reports/ERROR_ANALYSIS.md](reports/ERROR_ANALYSIS.md) | 36 examples documented; full-file counts pending |
| **Resume** | [Resume (Google Drive)](https://drive.google.com/file/d/1vCvnr9nXLtRZ8HUZFcPvcGa4xiVSGFpY/view?usp=sharing) | Included |

**Project Completion Note:** This project is still in progress and is **not yet completed**. The 10K ablation validation inference is currently running, and 10K-vs-20K comparison, `>= 30` categorized error examples, local model checkpoints, and Hugging Face Hub publishing remain pending or unarchived locally.

---

## 1. Problem Statement & Entity Types

Named Entity Recognition (NER) in Hindi presents unique challenges due to rich morphology, lack of capitalization cues in Devanagari script, and label noise in automatically projected corpora.

Given a tokenized Hindi sentence (`tokens`), the task is to extract all named entities in structured JSON format:

```json
{
  "entities": [
    {
      "text": "अरविंद कुमार",
      "type": "PER"
    }
  ]
}
```

Sentences without entities map to `{"entities": []}`.

### Target Entity Types

| Tag | Entity Type | Description |
|---|---|---|
| `PER` | Person | Names of individuals (`B-PER`, `I-PER`) |
| `ORG` | Organization | Companies, institutions, ministries, teams (`B-ORG`, `I-ORG`) |
| `LOC` | Location | Cities, states, countries, geographical places (`B-LOC`, `I-LOC`) |
| `O` | Outside | Non-entity tokens |

---

## 2. Dataset & Base Model

### Dataset: `ai4bharat/naamapadam` (`hi`)
- **Source:** [AI4Bharat Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) (ACL 2023)
- **Configuration:** `hi` (Hindi)
- **Columns:** `tokens` (list of strings), `ner_tags` (`Sequence(ClassLabel)` BIO integers)
- **Original Split Sizes:**
  - `train`: **985,787** rows (automatically projected labels — contains label noise)
  - `validation`: **13,460** rows
  - `test`: **867** rows (held-out benchmark — **never** used for training or model selection)

### Base Model: `Qwen/Qwen2.5-1.5B-Instruct`
- **Model ID:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Parameter Count:** ~1.54B parameters (under the `< 2B` open-weight requirement)
- **License:** Apache 2.0 (allows research and commercial use)
- **Role in Project:** Used for both the zero-shot structured-JSON baseline (Phase 4) and 4-bit NF4 QLoRA fine-tuning (Phase 5).
- **Why this model & Hindi tokenizer efficiency:** Qwen2.5-1.5B-Instruct is strong at instruction following and structured JSON generation while comfortably fitting on a free-tier T4 GPU (15–16 GB VRAM) with 4-bit NF4 QLoRA. Its multilingual BPE tokenizer covers Devanagari script without collapsing characters to `<unk>`, though Indic scripts typically tokenize into more subword tokens per word than English. Exact average tokens per Hindi test sentence can be measured reproducibly with [src/measure_cost.py](src/measure_cost.py) (`[PENDING: run on test_gold.jsonl and record exact value]`).

---

## 3. Project Status Overview

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Project setup, configuration, and repository hygiene | **COMPLETED** |
| Phase 2 | Exploratory data & label-noise analysis | **COMPLETED** |
| Phase 3 | Leakage-aware cleaning, BIO repair & JSONL conversion | **COMPLETED** |
| Phase 4 | Zero-shot baseline evaluation (`867` test sentences) | **COMPLETED** |
| Phase 5 | QLoRA fine-tuning (`20K` historical evaluation recorded; `10K` training done, validation inference **IN PROGRESS**) | **IN PROGRESS** |
| Phase 6 | Evaluation & bootstrap CI tooling (**DONE**); 10K validation metrics, 10K-vs-20K comparison & `>= 30` error examples (**PENDING**) | **IN PROGRESS / PENDING** |
| Phase 7 | Hugging Face Hub publishing (processed dataset & LoRA adapter) and final wrap-up | **PENDING** |

---

## 4. Project Directory Structure

```text
Hindi-NER-AI-Research/
├── .gitignore                                 # Ignores data/, checkpoints/, secrets, and caches
├── README.md                                  # Project overview, verified metrics, and status
├── requirements.txt                           # Python dependencies for local and GPU environments
├── cards/
│   ├── DATASET_CARD.md                        # Draft Hugging Face dataset card (pending publish)
│   └── MODEL_CARD.md                          # Draft Hugging Face model/adapter card (pending publish)
├── configs/
│   └── config.yaml                            # Central config (dataset, seed=42, model, LoRA, paths)
├── data/
│   ├── processed/
│   │   └── .gitkeep                           # Cleaned HF splits & jsonl/ stored on Drive (gitignored)
│   └── raw/
│       └── .gitkeep                           # Raw dataset cache directory (gitignored)
├── notebooks/
│   ├── .gitkeep
│   ├── Hindi_NER_Baseline_Experiment.ipynb    # Phase 4 zero-shot baseline notebook
│   ├── Hindi_NER_Phase2_Analysis.ipynb        # Phase 2–3 analysis, cleaning & JSONL conversion notebook
│   └── Hindi_NER_QLoRA_FineTuning.ipynb       # Phase 5 QLoRA fine-tuning setup notebook
├── outputs/
│   ├── baseline/
│   │   ├── .gitkeep
│   │   └── baseline_evaluation.json           # Verified Phase 4 zero-shot baseline metrics
│   ├── checkpoints/
│   │   └── .gitkeep                           # LoRA adapters gitignored (no weights stored locally)
│   ├── data_analysis/
│   │   ├── cleaning_summary.json              # Local NOT_YET_RUN placeholder (Colab run logged in reports/)
│   │   ├── data_quality_report.json           # Local NOT_YET_RUN placeholder (Colab run logged in reports/)
│   │   └── data_quality_report.md             # Local NOT_YET_RUN placeholder (Colab run logged in reports/)
│   └── error_analysis/
│       └── .gitkeep                           # Reserved for sentence-level error outputs (pending)
├── reports/
│   ├── BASELINE_EVALUATION.md                 # Zero-shot baseline evaluation report
│   ├── ERROR_ANALYSIS.md                      # 36 genuine categorized examples (full-file counts pending)
│   ├── FINAL_REPORT.md                        # Final assessment report (pending items clearly marked)
│   ├── PHASE3_DATA_PREPARATION.md             # Detailed log of Phase 3–4 execution & earlier Colab run
│   ├── QLORA_10000_ABLATION.md                # 10K QLoRA ablation report (validation inference pending)
│   └── QLORA_20000_EVALUATION.md              # Historical 20K QLoRA evaluation report
├── src/
│   ├── __init__.py
│   ├── bootstrap_ner.py                       # Reproducible sentence-level bootstrap CI CLI
│   ├── convert_to_json.py                     # BIO-to-JSONL converter (train, validation, test_gold)
│   ├── data_analysis.py                       # Phase 2 noise, duplicate, and cross-split overlap analysis
│   ├── data_cleaning.py                       # Phase 3 reproducible cleaning & BIO repair pipeline
│   ├── error_analysis.py                      # Automated error categorization & confusion-matrix CLI
│   ├── evaluate_baseline.py                   # Original Phase 4 baseline scorer (hardcoded Drive BASE_DIR)
│   ├── evaluate_ner.py                        # General-purpose occurrence-aware NER evaluation CLI
│   ├── export_report_pdf.py                   # Export FINAL_REPORT.md to PDF (Devanagari-friendly)
│   ├── infer_ner.py                           # Resumable GPU inference & prediction integrity verifier CLI
│   ├── measure_cost.py                        # Tokenizer tokens-per-sentence & inference cost CLI
│   ├── publish_hf.py                          # Safe HF dataset validator & uploader CLI
│   └── utils.py                               # Config loading, schema detection, BIO checks
└── tests/
    ├── __init__.py
    ├── test_bootstrap_ner.py                  # Bootstrap CI determinism, edge-case & CLI tests
    ├── test_convert_to_json.py                # JSONL conversion, order preservation, and validation tests
    ├── test_data_analysis.py                  # Phase 2 analysis unit tests
    ├── test_data_cleaning.py                  # Phase 3 cleaning, overlap, and BIO repair tests
    ├── test_error_analysis.py                 # Error categorization & markdown report unit tests
    ├── test_evaluate_ner.py                   # Occurrence-aware evaluation, JSON validity & CLI tests
    ├── test_infer_ner.py                      # Resume, duplicate/missing index & JSON validity tests
    ├── test_measure_cost.py                   # Tokenizer cost statistics & edge-case unit tests
    └── test_publish_hf.py                     # Dataset bundle validation & dry-run uploader tests
```

> **Artifact note:** Full processed datasets, JSONL exports, raw prediction JSONL files, and model checkpoints are not stored in this local repository (see [reports/PHASE3_DATA_PREPARATION.md](reports/PHASE3_DATA_PREPARATION.md) and Section 9). Locally, `outputs/data_analysis/` currently holds `NOT_YET_RUN` placeholder files from local scaffolding, while verified Colab Phase 2–3 counts are documented in [reports/PHASE3_DATA_PREPARATION.md](reports/PHASE3_DATA_PREPARATION.md) and [notebooks/Hindi_NER_Phase2_Analysis.ipynb](notebooks/Hindi_NER_Phase2_Analysis.ipynb).

---

## 5. Phase 1 — Project Setup (**COMPLETED**)

- Initialized a modular Python package (`src/`, `tests/`, `configs/`, `outputs/`, `reports/`).
- Centralized defaults in [configs/config.yaml](configs/config.yaml) (`seed: 42`, `max_seq_length: 512`, `min_tokens: 3`, `max_tokens: 128`, QLoRA defaults).
- Configured [.gitignore](.gitignore) to exclude raw/processed datasets, model weights (`*.safetensors`, `*.bin`, `*.pt`), checkpoints, intermediate JSONL outputs under `outputs/baseline/` and `outputs/error_analysis/` (while allowing the final `outputs/predictions.jsonl`), and credential files (`.env`, `*.token`, `huggingface_token.txt`).
- Pinned project dependencies in [requirements.txt](requirements.txt).

---

## 6. Phase 2 — Dataset & Label-Noise Analysis (**COMPLETED**)

Implemented in [src/data_analysis.py](src/data_analysis.py), [src/utils.py](src/utils.py), and [notebooks/Hindi_NER_Phase2_Analysis.ipynb](notebooks/Hindi_NER_Phase2_Analysis.ipynb). Test labels were **never** inspected or used to tune heuristics; the test split was checked only for row count and text-level overlap.

### Verified Findings (`ai4bharat/naamapadam`, `hi`)

| Metric | Train | Validation | Test |
|---|---:|---:|---:|
| Total rows | 985,787 | 13,460 | 867 |
| Extra duplicate rows (within split) | 22,613 | 5 | — |
| Invalid BIO sentences | 3,825 | 56 | — |
| Invalid BIO transitions | 5,513 | 74 | — |

### Cross-Split Sentence Overlap (Token-Sequence Level)
- **Train vs. Validation overlap:** `559` unique sentences
- **Train vs. Test overlap:** `16` unique sentences
- **Validation vs. Test overlap:** **`357` unique sentences** (41.2% of the 867-sentence held-out test set)

Discovering the 357-sentence validation–test overlap was critical to prevent data leakage during model selection.

### Dataset Card vs. Actual Data Audit
- Split sizes reported on the `ai4bharat/naamapadam` (`hi`) card matched the loaded splits (`985,787` / `13,460` / `867`).
- However, checking the data directly revealed substantial issues not highlighted in the split summary: `22,613` extra duplicate rows in `train` (and `5` in `validation`), `3,825` invalid BIO sequences in `train` (`56` in `validation`), `16` train–test overlaps, and **`357` validation–test overlaps**.

---

## 7. Phase 3 — Reproducible Data Cleaning & JSONL Conversion (**COMPLETED**)

Implemented in [src/data_cleaning.py](src/data_cleaning.py) and [src/convert_to_json.py](src/convert_to_json.py) (documented in [reports/PHASE3_DATA_PREPARATION.md](reports/PHASE3_DATA_PREPARATION.md)).

### Cleaning Rules Applied
1. **Leakage Prevention:** Removed every `train` row whose normalized token sequence appeared in `validation` or `test` (using test tokens only; test labels never accessed).
2. **Deduplication:** Removed exact duplicate sentences in `train`, retaining only the first occurrence.
3. **Structural Integrity:** Checked for empty sequences and token/tag length mismatches (`0` found).
4. **BIO Repair:** Repaired invalid `I-X` transitions (at sentence start, after `O`, or following a mismatched entity type) to `B-X` while preserving valid `I-X` continuations.
5. **Leak-Free Validation Split:** Preserved `validation_original` (`13,460` rows) and created `validation_model_selection` (`13,103` rows) by excluding the `357` test-overlapping sentences.
6. **Test Preservation:** Kept the `test` split (`867` rows) completely untouched.

### Verified Cleaning, BIO Repair & JSONL Counts

| Metric | Result |
|---|---:|
| Original training rows | 985,787 |
| Overlap rows removed (`val`-only: 670, `val+test`: 20, `test`-only: 0) | 690 |
| Duplicate rows removed | 22,482 |
| Empty / length-mismatch rows removed | 0 |
| **Final clean training rows (`train.jsonl`)** | **962,615** |
| Training sentences repaired / BIO tags repaired (`I-ORG -> B-ORG`: 3,706; `I-PER -> B-PER`: 1,263; `I-LOC -> B-LOC`: 400) | 3,729 / 5,369 |
| Original validation rows (`validation_original`) | 13,460 |
| Excluded from validation (test overlap) | 357 |
| **Model-selection validation rows (`validation.jsonl`)** | **13,103** |
| **Held-out test rows (`test_gold.jsonl`)** | **867** |

---

## 8. Phase 4 — Zero-Shot Baseline Evaluation (**COMPLETED**)

Evaluated `Qwen/Qwen2.5-1.5B-Instruct` (~1.544B parameters) zero-shot on all **867** held-out test sentences using an NVIDIA Tesla T4 GPU ([notebooks/Hindi_NER_Baseline_Experiment.ipynb](notebooks/Hindi_NER_Baseline_Experiment.ipynb) and [src/evaluate_baseline.py](src/evaluate_baseline.py), results saved in [outputs/baseline/baseline_evaluation.json](outputs/baseline/baseline_evaluation.json) and documented in [reports/BASELINE_EVALUATION.md](reports/BASELINE_EVALUATION.md)). Scoring uses exact `(text, type)` entity-level matching; malformed JSON predictions are treated as empty entity predictions (`[]`).

### Verified Baseline Test Results

| Entity Type | Precision | Recall | F1-Score | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| `PER` | 24.08% | 5.92% | 9.50% | 46 | 145 | 731 |
| `ORG` | 24.67% | 7.30% | 11.26% | 37 | 113 | 470 |
| `LOC` | 15.15% | 3.33% | 5.46% | 20 | 112 | 580 |
| **Overall Micro** | **21.78%** | **5.47%** | **8.74%** | **103** | **370** | **1,781** |

- **Valid JSON predictions:** `175` / `867`
- **Invalid JSON predictions:** `692` / `867` (**`79.82%` invalid**)
- **Inference duration:** 39 minutes 12 seconds

---

## 9. Phase 5 — QLoRA Fine-Tuning Experiments

### A. Historical 20K QLoRA Experiment (**Evaluation Metrics Recorded — Checkpoints Not Archived Locally**)

Full details are documented in [reports/QLORA_20000_EVALUATION.md](reports/QLORA_20000_EVALUATION.md).

- **Configuration:** `Qwen/Qwen2.5-1.5B-Instruct`, `ai4bharat/naamapadam` (`hi`), `20,000` training examples, `seed = 42`, `epochs = 1`, `learning_rate = 0.0002`, `per_device_batch_size = 1`, `gradient_accumulation = 8`, evaluated on `867` held-out test sentences. *(Note: `configs/config.yaml` defaults to `max_seq_length: 512`, whereas `notebooks/Hindi_NER_QLoRA_FineTuning.ipynb` uses `MAX_LENGTH = 1152` to avoid truncating chat-formatted JSON answers; training runtime/hardware for the completed 20K run are not recorded in local artifacts.)*

#### Recorded 20K QLoRA Test Results (`867` Sentences)

| Entity Type | Precision | Recall | F1-Score | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| `PER` | 80.62% | 66.92% | 73.14% | 520 | 125 | 257 |
| `ORG` | 51.35% | 59.96% | 55.32% | 304 | 288 | 203 |
| `LOC` | 61.10% | 74.33% | 67.07% | 446 | 284 | 154 |
| **Overall Micro** | **64.565%** | **67.410%** | **65.957%** | **1,270** | **697** | **614** |

- **JSON validity:** `861` valid, `6` invalid (**`0.69%` invalid**)
- **Bootstrap 95% CI (Overall Micro F1):** **`63.27% – 68.65%`** (`2,000` sentence-level resamples, `seed = 42`)
- **Comparison vs. Zero-Shot Baseline:** `8.74%` -> `65.96%` micro F1 (**`+57.22` percentage points**). Even the lower bound of the 95% CI (`63.27%`) is `+54.53` percentage points above the baseline (`8.74%`), so the gain is far larger than sampling noise on the 867-sentence test split.
- **Local Artifact Caveat:** Final 20K LoRA adapter weights (`outputs/checkpoints/`), raw 20K prediction JSONL files, and training/validation loss logs are **not** stored in this local repository.

### B. 10K QLoRA Ablation Experiment (**IN PROGRESS — Validation Inference Pending**)

Full details are tracked in [reports/QLORA_10000_ABLATION.md](reports/QLORA_10000_ABLATION.md).

- **Configuration:** `Qwen/Qwen2.5-1.5B-Instruct`, `ai4bharat/naamapadam` (`hi`), `10,000` training examples, `seed = 42`, `epochs = 1`, `learning_rate = 0.0002`, `per_device_batch_size = 1`, `gradient_accumulation = 8`.
- **Completed Training Metrics:**
  - Training loss: ~`0.074838`
  - Validation loss: ~`0.078576`
  - Training runtime: `4,949 seconds`
- **Pending Work:** Validation inference is currently running separately in Google Colab. Validation entity-level metrics (`Precision`, `Recall`, `F1`), JSON validity, bootstrap confidence intervals, and any comparison with the 20K model remain **PENDING / NOT YET AVAILABLE**.

---

## 10. Automated Testing (**48 Passed**)

All unit test suites pass locally.

Command:
```bash
python -m pytest tests/ -v
```

Verified output:
```text
48 passed in 9.94s
```

Test suites:
- [tests/test_data_analysis.py](tests/test_data_analysis.py) — Column detection, tag decoding, BIO transition validation, entity extraction, and duplicate/noise/overlap checks.
- [tests/test_data_cleaning.py](tests/test_data_cleaning.py) — BIO repair, valid `I-X` preservation, malformed-row accounting, deduplication, cross-split overlap removal, and test-label preservation.
- [tests/test_convert_to_json.py](tests/test_convert_to_json.py) — JSONL formatting, record-order preservation, and token/tag length mismatch rejection.
- [tests/test_evaluate_ner.py](tests/test_evaluate_ner.py) — Strict occurrence-aware matching (`PER`, `ORG`, `LOC`, micro-F1), repeated entity multiplicity, malformed JSON/schema rejection, empty entity lists, and CLI output saving.
- [tests/test_bootstrap_ner.py](tests/test_bootstrap_ner.py) — Deterministic sentence-level bootstrap resampling (`2,000` resamples, seed `42`, 95% CIs), zero-division safety, occurrence-aware consistency, and CLI execution.
- [tests/test_error_analysis.py](tests/test_error_analysis.py) — Error categorization (`invalid_json`, `type_confusion`, `boundary_mismatch`, `duplicate_mismatch`, `spurious_entity`, `omitted_entity`), confusion matrix, and markdown report generation.
- [tests/test_measure_cost.py](tests/test_measure_cost.py) — Tokenizer token-count statistics, percentile calculation, and invalid-input validation.

---

## 11. Installation & Reproducibility Instructions

### 1. Clone the Repository

Clone the project:

```bash
git clone https://github.com/thulasipriya23/Hindi-NER-AI-Research.git
```

Navigate into the project directory:

```bash
cd Hindi-NER-AI-Research
```

### 2. Create and Activate a Virtual Environment

Create the virtual environment:

```bash
python -m venv .venv
```

Activate on Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Activate on Linux / macOS / Colab / Kaggle:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Unit Tests

```bash
python -m pytest tests/ -v
```

### 5. Run Data Preparation CLI Scripts

Phase 2 — Dataset and label-noise analysis:

```bash
python -m src.data_analysis --config configs/config.yaml
```

Phase 3 — Reproducible cleaning and BIO repair:

```bash
python -m src.data_cleaning --config configs/config.yaml --batch-size 2000
```

Phase 3 — BIO-to-JSONL conversion:

```bash
python -m src.convert_to_json --dataset-dir data/processed --output-dir data/processed/jsonl
```

### 6. Run Evaluation & Bootstrap Confidence Interval Scripts

Strict occurrence-aware NER evaluation (works on validation or test JSONL files; [src/evaluate_baseline.py](src/evaluate_baseline.py) uses hardcoded Google Drive paths and takes no CLI flags):

```bash
python -m src.evaluate_ner \
    --predictions outputs/val_predictions.jsonl \
    --gold data/processed/jsonl/validation.jsonl \
    --output outputs/val_evaluation.json
```

Sentence-level percentile bootstrap confidence intervals (`2,000` resamples, seed `42`, `95%` CI by default):

```bash
python -m src.bootstrap_ner \
    --predictions outputs/val_predictions.jsonl \
    --gold data/processed/jsonl/validation.jsonl \
    --output outputs/val_bootstrap_ci.json
```

*(Note: `requirements.txt` also lists `seqeval>=1.2.2`, while [src/evaluate_baseline.py](src/evaluate_baseline.py) and [src/evaluate_ner.py](src/evaluate_ner.py) implement strict JSON entity `(text, type)` matching directly.)*

### Automated Error Analysis & Tokenizer Cost Scripts

Categorize sentence-level mistakes (invalid JSON, type confusion matrix, boundary mismatches, duplicate mismatches, spurious FPs, omitted FNs) into JSON and a markdown table of `>= 30` examples:

```bash
python -m src.error_analysis \
    --predictions outputs/predictions.jsonl \
    --gold data/processed/jsonl/test_gold.jsonl \
    --output-json outputs/error_analysis/error_summary.json \
    --output-md outputs/error_analysis/error_examples.md \
    --max-examples 40
```

Measure average tokenizer tokens per Hindi test sentence (and optionally record GPU inference time):

```bash
python -m src.measure_cost \
    --gold data/processed/jsonl/test_gold.jsonl \
    --model-id Qwen/Qwen2.5-1.5B-Instruct \
    --output outputs/cost_summary.json
```

### 7. Experiment Notebooks

- [notebooks/Hindi_NER_Phase2_Analysis.ipynb](notebooks/Hindi_NER_Phase2_Analysis.ipynb) — Exploratory dataset analysis, Phase 3 cleaning, and JSONL conversion.
- [notebooks/Hindi_NER_Baseline_Experiment.ipynb](notebooks/Hindi_NER_Baseline_Experiment.ipynb) — Zero-shot baseline inference on `test_gold.jsonl`.
- [notebooks/Hindi_NER_QLoRA_FineTuning.ipynb](notebooks/Hindi_NER_QLoRA_FineTuning.ipynb) — 4-bit QLoRA fine-tuning setup for `Qwen/Qwen2.5-1.5B-Instruct`.

### Repository Hygiene Note
- Do **not** commit raw/processed datasets (`data/raw/`, `data/processed/`), model checkpoints (`outputs/checkpoints/`, `*.safetensors`, `*.bin`, `*.pt`), or private Hugging Face tokens (`.env`, `*.token`) to GitHub. These are excluded in [.gitignore](.gitignore).

---

## 12. What Did Not Work, Limits Hit & What Was Tried

- **Google Colab Free-Tier GPU Quota Interruption (`1,549 / 2,500` steps):** An earlier 20K QLoRA training run hit Google Colab's free T4 quota at ~62% (`1,549 / 2,500` steps) with no saved checkpoint (documented in [reports/PHASE3_DATA_PREPARATION.md](reports/PHASE3_DATA_PREPARATION.md)).
  - *What I tried / fixed:* Switched to saving checkpoints and outputs to Google Drive, ran a smaller `10K` ablation (`4,949s` training completed), and built resumable inference in [src/infer_ner.py](src/infer_ner.py) that flushes every single prediction immediately and supports `--backup-path`.
- **Zero-Shot Structured JSON Output (`79.82%` invalid):** Prompting `Qwen/Qwen2.5-1.5B-Instruct` zero-shot yielded `692` invalid JSON outputs out of `867` test sentences, English transliterations instead of Hindi spans, and slow inference (`39m 12s` on T4).
  - *What I tried / fixed:* Fine-tuned with 4-bit NF4 QLoRA on cleaned structured JSON targets, reducing invalid JSON from `79.82%` to `0.69%` (`6 / 867`) on the 20K run.
- **Output Truncation on Long Multi-Entity Sentences:** Inspection of validation predictions (`index: 13, 67, 186, 359, 394, 419`) showed mid-JSON cutoffs when sentences had 8–27 entities.
  - *What I tried / fixed:* Set `--max-new-tokens 512` as the default in [src/infer_ner.py](src/infer_ner.py) and documented the exact truncation failure mode in [reports/ERROR_ANALYSIS.md](reports/ERROR_ANALYSIS.md).
- **`max_seq_length` Truncation Risk:** The initial config default (`512` in [configs/config.yaml](configs/config.yaml)) was too short for chat-formatted Hindi prompts with JSON targets; the training notebook overrides this to `MAX_LENGTH = 1152`.
- **Memory & Storage Limits on Free Tier:** Full `962,615`-row processed JSONL files and LoRA adapter weights are too large for GitHub, so large splits are excluded via `.gitignore` and hosted via Google Drive / Hugging Face (`thulasipriyaa/hindi-ner-processed` and `thulasipriyaa/hindi-ner-qlora`).

### Reproduce Test Scores From the Published Adapter

```bash
# 1. Run resumable inference on untouched test_gold.jsonl (867 rows)
python -m src.infer_ner \
    --gold data/processed/jsonl/test_gold.jsonl \
    --output outputs/predictions.jsonl \
    --base-model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter-id thulasipriyaa/hindi-ner-qlora \
    --max-new-tokens 512 \
    --backup-path outputs/predictions.backup.jsonl

# 2. Verify row count (867), zero duplicates/missing indices, and JSON validity
python -m src.infer_ner --gold data/processed/jsonl/test_gold.jsonl --output outputs/predictions.jsonl --verify-only

# 3. Score with occurrence-aware exact matching & 95% bootstrap CIs
python -m src.evaluate_ner --predictions outputs/predictions.jsonl --gold data/processed/jsonl/test_gold.jsonl --output outputs/test_eval.json
python -m src.bootstrap_ner --predictions outputs/predictions.jsonl --gold data/processed/jsonl/test_gold.jsonl --output outputs/test_bootstrap.json
python -m src.measure_cost --gold data/processed/jsonl/test_gold.jsonl --model-id Qwen/Qwen2.5-1.5B-Instruct --output outputs/cost_summary.json
```

---

## 13. What I Would Do Next (With One More Week & a Bigger GPU)

1. **Scale clean training data & multi-seed runs:** Train on `50K–100K+` cleaned rows across 2–3 random seeds to measure training variance directly (not just bootstrap test-set variance).
2. **Reduce machine-label noise further:** Hand-label 100 validation sentences to quantify label noise by entity type (`PER`/`ORG`/`LOC`), then test confidence/agreement filtering—especially for `ORG`, which has the lowest F1 (`55.32%`).
3. **Constrained JSON decoding:** Enforce valid JSON grammar during inference to eliminate the remaining `0.69%` invalid outputs (`6 / 867`).
4. **Compare against an encoder baseline:** Fine-tune `MuRIL` or `IndicBERT` on the exact same cleaned split and compare accuracy, inference speed, and cost against the generative Qwen model.
5. **Generalization checks:** Evaluate the Hindi fine-tuned model on a sample of English NER (e.g., CoNLL-2003) and another `ai4bharat/naamapadam` Indian language config without further training.

---

## 14. Remaining Assessment Tasks (**IN PROGRESS / PENDING**)

1. **IN PROGRESS — Phase 5 (10K Ablation):** Complete the ongoing 10K validation inference/download and archive the full validation predictions JSONL.
2. **PENDING — Phase 6 (Ablation, Error Analysis & Cost):**
   - Score the 10K validation predictions using [src/evaluate_ner.py](src/evaluate_ner.py) and [src/bootstrap_ner.py](src/bootstrap_ner.py), and complete [reports/QLORA_10000_ABLATION.md](reports/QLORA_10000_ABLATION.md).
   - Archive test-split `outputs/predictions.jsonl` (867 lines, in test order) using resumable [src/infer_ner.py](src/infer_ner.py).
   - Run [src/error_analysis.py](src/error_analysis.py) on the complete prediction file to add full-file category totals and confusion matrix to [reports/ERROR_ANALYSIS.md](reports/ERROR_ANALYSIS.md) *(36 genuine categorized examples are already populated)*.
   - Run [src/measure_cost.py](src/measure_cost.py) and record average Hindi tokens per test sentence plus fine-tuned GPU inference time.
3. **IN PROGRESS — Phase 7 (Publishing & Final Documentation):**
   - Both Hugging Face repos (`thulasipriyaa/hindi-ner-qlora` and `thulasipriyaa/hindi-ner-processed`) are **verified public (`HTTP 200`)**; confirm processed JSONL files (`train.jsonl`, `validation.jsonl`, `test_gold.jsonl`) and `README.md` card are uploaded to `thulasipriyaa/hindi-ner-processed`.

### Submission Checklist

| Required Item | Status | Link / Location |
|---|---|---|
| 1. Hugging Face model repo (with model card) | **Public (`HTTP 200`)** | [thulasipriyaa/hindi-ner-qlora](https://huggingface.co/thulasipriyaa/hindi-ner-qlora) |
| 2. Hugging Face dataset repo (with dataset card) | **Public (`HTTP 200`)** *(confirm JSONL files uploaded)* | [thulasipriyaa/hindi-ner-processed](https://huggingface.co/datasets/thulasipriyaa/hindi-ner-processed) |
| 3. Public GitHub repo (code, notebooks, scorer, report, `predictions.jsonl`) | **Active** *(`predictions.jsonl` pending final test run)* | [thulasipriya23/Hindi-NER-AI-Research](https://github.com/thulasipriya23/Hindi-NER-AI-Research) |
| 4. Resume link in README | **Included** | [Resume (Google Drive)](https://drive.google.com/file/d/1vCvnr9nXLtRZ8HUZFcPvcGa4xiVSGFpY/view?usp=sharing) |

---

## 15. References & Tools Used

- **Dataset:** Mhaske et al. (2023), *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages* (ACL 2023) — [ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam)
- **Base Model:** Qwen Team — [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Libraries:** Hugging Face `datasets`, `transformers`, `peft`, `bitsandbytes`, `trl`, `accelerate`, `huggingface_hub`, `pytest`, and `seqeval`.
- **AI / Coding Assistance:** Used **Antigravity** and **ChatGPT** for scaffolding CLI scripts (`src/`), unit tests (`tests/`), report formatting, and documentation review. All dataset choices, cleaning rules, training runs, and reported numbers were executed and verified by the author.

---

## 16. Author & Links

- **Author:** B. Thulasi Priya
- **Resume:** [Resume (Google Drive)](https://drive.google.com/file/d/1vCvnr9nXLtRZ8HUZFcPvcGa4xiVSGFpY/view?usp=sharing)
- **GitHub Profile:** [https://github.com/thulasipriya23](https://github.com/thulasipriya23)
- **GitHub Repository:** [https://github.com/thulasipriya23/Hindi-NER-AI-Research](https://github.com/thulasipriya23/Hindi-NER-AI-Research)
- **Hugging Face Model (QLoRA Adapter):** [https://huggingface.co/thulasipriyaa/hindi-ner-qlora](https://huggingface.co/thulasipriyaa/hindi-ner-qlora) *(verified public `HTTP 200`; card draft: [cards/MODEL_CARD.md](cards/MODEL_CARD.md))*
- **Hugging Face Processed Dataset:** [https://huggingface.co/datasets/thulasipriyaa/hindi-ner-processed](https://huggingface.co/datasets/thulasipriyaa/hindi-ner-processed) *(verified public `HTTP 200`; card: [cards/DATASET_CARD.md](cards/DATASET_CARD.md))*
- **Final Report (Markdown / PDF):** [reports/FINAL_REPORT.md](reports/FINAL_REPORT.md) / [reports/Hindi_NER_Final_Assessment_Report.pdf](reports/Hindi_NER_Final_Assessment_Report.pdf)
