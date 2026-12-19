# Hindi Named Entity Recognition (NER) on Naamapadam

An end-to-end, reproducible Hindi Named Entity Recognition (NER) research project built on the [ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) (hi) dataset using [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (~1.54B parameters).

This repository documents dataset noise analysis, leakage-aware data preparation, BIO-to-JSONL target conversion, zero-shot baseline evaluation, and 4-bit QLoRA fine-tuning under strict train/validation/test separation.

> Assessment Status: Phases 1–4 COMPLETED | Phase 5 (QLoRA Fine-Tuning) IN PROGRESS | Phases 6–7 PENDING
> No fine-tuned training metrics, model checkpoints, test-set evaluation scores, or Hugging Face publishing results are claimed as complete until verified.

---

## 1. Problem Statement & Entity Types

Named Entity Recognition (NER) in Hindi presents unique challenges due to rich morphology, lack of capitalization cues in Devanagari script, and label noise in large-scale automatically projected corpora.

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
  - `test`: **867** rows (held-out benchmark — **never** used for training or checkpoint selection)

### Base Model: `Qwen/Qwen2.5-1.5B-Instruct`
- **Model ID:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Parameter Count:** ~1.54B parameters (under the `< 2B` open-weight requirement)
- **License:** Apache 2.0
- **Role in Project:** Used for both the zero-shot structured-JSON baseline (Phase 4) and 4-bit NF4 QLoRA fine-tuning (Phase 5).

---

## 3. Project Status Overview

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Project setup, configuration, and repository hygiene | **COMPLETED** |
| Phase 2 | Exploratory data & label-noise analysis | **COMPLETED** |
| Phase 3 | Leakage-aware cleaning, BIO repair & JSONL conversion | **COMPLETED** |
| Phase 4 | Zero-shot baseline evaluation (`867` test sentences) | **COMPLETED** |
| Phase 5 | QLoRA fine-tuning (`Qwen/Qwen2.5-1.5B-Instruct`) | **IN PROGRESS** |
| Phase 6 | Fine-tuned test evaluation, `predictions.jsonl` & `>= 30` error analysis | **PENDING** |
| Phase 7 | Hugging Face publishing & final documentation | **PENDING** |

---

## 4. Project Directory Structure

```text
Hindi-NER-AI-Research/
├── .gitignore                               # Ignores data/, checkpoints/, secrets, and caches
├── requirements.txt                         # Python dependencies for local and GPU environments
├── README.md                                # Project overview, verified results, and status
├── configs/
│   └── config.yaml                          # Central config (dataset, seed=42, model, LoRA, paths)
├── data/
│   ├── raw/                                 # Raw downloaded dataset cache (gitignored)
│   └── processed/                           # Cleaned Hugging Face splits & jsonl/ (gitignored)
├── notebooks/
│   ├── Hindi_NER_Phase2_Analysis.ipynb      # Phase 2 exploration & quality analysis notebook
│   ├── Hindi_NER_Baseline_Experiment.ipynb  # Phase 4 zero-shot baseline notebook
│   └── Hindi_NER_QLoRA_FineTuning.ipynb     # Phase 5 QLoRA fine-tuning notebook
├── outputs/
│   ├── baseline/
│   │   └── baseline_evaluation.json         # Verified Phase 4 baseline metrics
│   ├── checkpoints/                         # Fine-tuned LoRA adapters (gitignored)
│   ├── data_analysis/
│   │   ├── cleaning_summary.json            # Phase 3 data cleaning summary artifact
│   │   ├── data_quality_report.json         # Phase 2 data quality report (JSON)
│   │   └── data_quality_report.md           # Phase 2 data quality report (Markdown)
│   └── error_analysis/                      # Phase 6 error inspection outputs (pending)
├── reports/
│   └── PHASE3_DATA_PREPARATION.md           # Detailed log of Phases 3–5 execution & verified counts
├── src/
│   ├── __init__.py
│   ├── utils.py                             # Config loading, dynamic schema detection, BIO checks
│   ├── data_analysis.py                     # Phase 2 noise, duplicate, and cross-split overlap analysis
│   ├── data_cleaning.py                     # Phase 3 reproducible cleaning & BIO repair pipeline
│   ├── convert_to_json.py                   # BIO-to-JSONL converter (`train`, `validation`, `test_gold`)
│   └── evaluate_baseline.py                 # Exact entity-level P/R/F1 & JSON validity scorer
└── tests/
    ├── __init__.py
    ├── test_data_analysis.py                # Phase 2 analysis unit tests
    ├── test_data_cleaning.py                # Phase 3 cleaning, overlap, and BIO repair tests
    └── test_convert_to_json.py              # JSONL conversion, order preservation, and validation tests
```

> **Artifact note:** Full large processed datasets, JSONL exports, and Drive-backed run artifacts are documented in [reports/PHASE3_DATA_PREPARATION.md](reports/PHASE3_DATA_PREPARATION.md). In this local repository, `outputs/data_analysis/` contains `cleaning_summary.json`, `data_quality_report.json`, and `data_quality_report.md`.

---

## 5. Phase 1 — Project Setup (**COMPLETED**)

- Initialized a modular Python package (`src/`, `tests/`, `configs/`, `outputs/`, `reports/`).
- Centralized experiment configuration in `configs/config.yaml` (`seed: 42`, `max_seq_length: 512`, `min_tokens: 3`, `max_tokens: 128`, QLoRA defaults).
- Configured `.gitignore` to exclude raw/processed datasets, model weights (`*.safetensors`, `*.bin`, `*.pt`), checkpoints, and credential files (`.env`, `*.token`, `huggingface_token.txt`).
- Pinned core dependencies in `requirements.txt` (`datasets>=3.6.0,<6.0.0`, `transformers>=4.45.0`, `peft>=0.13.0`, `accelerate>=0.34.0`, `bitsandbytes>=0.43.0`, `trl>=0.11.0`, `seqeval>=1.2.2`, `pytest>=8.0.0`).

---

## 6. Phase 2 — Dataset & Label-Noise Analysis (**COMPLETED**)

Implemented in `src/data_analysis.py`, `src/utils.py`, and `notebooks/Hindi_NER_Phase2_Analysis.ipynb`. Test labels were **never** inspected or used to tune heuristics; the test split was checked only for row count and text-level overlap.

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

Discovering the 357-sentence validation–test overlap was critical to prevent data leakage during checkpoint selection.

---

## 7. Phase 3 — Reproducible Data Cleaning & JSONL Conversion (**COMPLETED**)

Implemented in [src/data_cleaning.py](src/data_cleaning.py) and [src/convert_to_json.py](src/convert_to_json.py) (documented in [reports/PHASE3_DATA_PREPARATION.md](reports/PHASE3_DATA_PREPARATION.md)).

### Cleaning Rules Applied
1. **Leakage Prevention:** Removed every `train` row whose normalized token sequence appeared in `validation` or `test` (using test tokens only; test labels never accessed).
2. **Deduplication:** Removed exact duplicate sentences in `train`, retaining only the first occurrence.
3. **Structural Integrity:** Checked for empty sequences and token/tag length mismatches (`0` found).
4. **BIO Repair:** Repaired invalid `I-X` transitions (at sentence start, after `O`, or following a mismatched entity type) to `B-X` while preserving valid `I-X` continuations. When `src/data_cleaning.py` runs, every repair is written to `outputs/data_analysis/bio_repairs_log.jsonl` (backed up on Google Drive from the Colab Phase 3 run; not stored in the local repository).
5. **Leak-Free Validation Split:** Preserved `validation_original` (`13,460` rows) and created `validation_model_selection` (`13,103` rows) by excluding the `357` test-overlapping sentences.
6. **Test Preservation:** Kept the `test` split (`867` rows) completely untouched.

### Verified Cleaning & BIO Repair Counts

| Metric | Result |
|---|---:|
| Original training rows | 985,787 |
| Removed validation-only overlap | 670 |
| Removed validation-and-test overlap | 20 |
| Removed test-only overlap | 0 |
| Total overlap rows removed | 690 |
| Duplicate rows removed | 22,482 |
| Empty / length-mismatch rows removed | 0 |
| **Final clean training rows** | **962,615** |
| Training sentences repaired | 3,729 |
| Total BIO tags repaired (`I-ORG -> B-ORG`: 3,706; `I-PER -> B-PER`: 1,263; `I-LOC -> B-LOC`: 400) | 5,369 |
| Original validation rows (`validation_original`) | 13,460 |
| Excluded from validation (test overlap) | 357 |
| **Model-selection validation rows (`validation_model_selection`)** | **13,103** |
| **Held-out test rows (`test`)** | **867** |

### JSONL Conversion Counts (`src/convert_to_json.py`)
- `train.jsonl`: **962,615** verified valid JSONL rows
- `validation.jsonl`: **13,103** verified valid JSONL rows
- `test_gold.jsonl`: **867** verified valid JSONL rows

---

## 8. Phase 4 — Zero-Shot Baseline Evaluation (**COMPLETED**)

Evaluated `Qwen/Qwen2.5-1.5B-Instruct` (~1.544B parameters) zero-shot on all **867** held-out test sentences using an NVIDIA Tesla T4 GPU ([notebooks/Hindi_NER_Baseline_Experiment.ipynb](notebooks/Hindi_NER_Baseline_Experiment.ipynb) and [src/evaluate_baseline.py](src/evaluate_baseline.py), results saved in [outputs/baseline/baseline_evaluation.json](outputs/baseline/baseline_evaluation.json)). Scoring uses exact `(entity_text, entity_type)` matching; malformed JSON predictions are treated as empty entity predictions (`[]`).

### Verified Baseline Test Results

| Entity Type | Precision | Recall | F1-Score | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| `PER` | 24.08% | 5.92% | 9.50% | 46 | 145 | 731 |
| `ORG` | 24.67% | 7.30% | 11.26% | 37 | 113 | 470 |
| `LOC` | 15.15% | 3.33% | 5.46% | 20 | 112 | 580 |
| **Overall Micro** | **21.78%** | **5.47%** | **8.74%** | **103** | **370** | **1,781** |

### JSON Validity & Runtime
- **Valid JSON predictions:** `175` / `867`
- **Invalid JSON predictions:** `692` / `867` (**`79.82%` invalid**)
- **Inference duration:** 39 minutes 12 seconds

**Key takeaway:** Without fine-tuning, the 1.5B zero-shot model fails to adhere reliably to strict JSON output (`79.82%` invalid) and exhibits low recall (`5.47%`), motivating QLoRA fine-tuning on structured Hindi NER examples.

---

## 9. Phase 5 — QLoRA Fine-Tuning (**IN PROGRESS — NOT COMPLETED**)

Configured in [configs/config.yaml](configs/config.yaml) and [notebooks/Hindi_NER_QLoRA_FineTuning.ipynb](notebooks/Hindi_NER_QLoRA_FineTuning.ipynb).

### Training Configuration (Current Kaggle Run vs. `configs/config.yaml`)

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` (~1.548B parameters) |
| Framework | Hugging Face `transformers` + `peft` + `bitsandbytes` |
| Method / Quantization | QLoRA (4-bit NF4) |
| LoRA rank (`r`) / `lora_alpha` | `16` / `32` |
| LoRA dropout / target modules | `0.05` / `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Trainable parameters | `4,358,144` (`0.2815%`) |
| Sequence length (`MAX_LENGTH`) | `1152` in training notebook / Kaggle run (`configs/config.yaml` default: `512`) |
| Training subset | `20,000` examples (from cleaned `train`) |
| Validation split | `13,103` examples (`validation_model_selection`) |
| Epochs / Batch size / Grad accum | `1` / `1` / `8` |
| Learning rate / Seed | `0.0002` / `42` |
| Current GPU environment | Kaggle NVIDIA Tesla T4 |

> **Sequence Length Clarification:** [configs/config.yaml](configs/config.yaml) stores an initial `max_seq_length: 512`, whereas the actual fine-tuning setup in [notebooks/Hindi_NER_QLoRA_FineTuning.ipynb](notebooks/Hindi_NER_QLoRA_FineTuning.ipynb) and the Kaggle run uses `MAX_LENGTH = 1152`. Because full chat-formatted sequences (system prompt + Hindi sentence + JSON target) reach up to `1,118` tokens in the 20,000-example training subset and `1,106` tokens in validation, using `1152` prevents truncating target JSON answers (`0` empty answer targets).

### Honest Progress Log
- **Earlier Google Colab T4 attempt:** Reached `1,549` of `2,500` steps (~62%) before Google Colab GPU usage limits interrupted the session; **no checkpoint was saved**.
- **Current Kaggle Tesla T4 run:** **IN PROGRESS**. Final training loss, validation loss, training runtime, and saved LoRA adapter checkpoint remain **PENDING**.

---

## 10. Automated Testing (**12 Passed**)

Local test execution recorded in [reports/PHASE3_DATA_PREPARATION.md](reports/PHASE3_DATA_PREPARATION.md):

```powershell
python -m pytest tests/ -v
```

```text
12 passed in 18.83s
```

Test suites:
- `tests/test_data_analysis.py` — Column detection, tag decoding, BIO transition validation, entity extraction, duplicate/noise/overlap checks.
- `tests/test_data_cleaning.py` — BIO repair, valid `I-X` preservation, malformed-row accounting, deduplication, cross-split overlap removal, and test-label preservation.
- `tests/test_convert_to_json.py` — JSONL formatting, record-order preservation, and token/tag length mismatch rejection.

---

## 11. Installation & Reproducibility Instructions

### 1. Environment Setup
```bash
git clone <your-repo-url>
cd Hindi-NER-AI-Research

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS / Colab / Kaggle:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Unit Tests & Supported CLI Scripts
```bash
# Run all unit tests
python -m pytest tests/ -v

# Phase 2: Dataset & label-noise analysis (supports --config and optional --max-rows)
python -m src.data_analysis --config configs/config.yaml

# Phase 3: Reproducible cleaning (supports --config and --batch-size)
python -m src.data_cleaning --config configs/config.yaml --batch-size 2000

# Phase 3: BIO-to-JSONL conversion (supports --dataset-dir and --output-dir)
python -m src.convert_to_json --dataset-dir data/processed --output-dir data/processed/jsonl

# Phase 4: Score baseline predictions (uses BASE_DIR in src/evaluate_baseline.py; takes no CLI flags)
python -m src.evaluate_baseline
```

### 3. Training & Experiment Notebooks
- `notebooks/Hindi_NER_Phase2_Analysis.ipynb` — Exploratory dataset and label-noise analysis.
- `notebooks/Hindi_NER_Baseline_Experiment.ipynb` — Zero-shot baseline inference on `test_gold.jsonl`.
- `notebooks/Hindi_NER_QLoRA_FineTuning.ipynb` — 4-bit QLoRA fine-tuning of `Qwen/Qwen2.5-1.5B-Instruct`.

### Repository Hygiene Note
- Do **not** commit raw/processed datasets (`data/raw/`, `data/processed/`), model checkpoints (`outputs/checkpoints/`, `*.safetensors`, `*.bin`, `*.pt`), or private Hugging Face tokens (`.env`, `*.token`) to GitHub. These are excluded in `.gitignore`.

---

## 12. Remaining Assessment Tasks (**IN PROGRESS / PENDING**)

1. **IN PROGRESS — Phase 5:** Complete QLoRA fine-tuning on Kaggle Tesla T4, save the best LoRA adapter checkpoint using `validation_model_selection` (`13,103` rows), and record final training/validation loss.
2. **PENDING — Phase 6:** Run fine-tuned inference on the `867` held-out test sentences, generate `predictions.jsonl`, compute entity-level Precision/Recall/F1 and JSON validity rate, perform ablation/comparison against the `8.74%` micro-F1 baseline, and analyze at least `30` categorized model errors.
3. **PENDING — Phase 7:** Publish the processed dataset and fine-tuned LoRA adapter to Hugging Face Hub and update this README with verified final metrics and artifact links.

---

## 13. References

- **Dataset:** Mhaske et al. (2023), *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages* (ACL 2023) — [ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam)
- **Base Model:** Qwen Team — [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Libraries:** Hugging Face `datasets`, `transformers`, `peft`, `bitsandbytes`, `trl`, and `seqeval`.

---

## 14. Author & Links

- **Author:** *[Add your name]*
- **GitHub Repository:** *[Placeholder — add GitHub repository URL]*
- **Hugging Face Model (LoRA Adapter):** *[Pending Phase 7 publishing]*
- **Hugging Face Processed Dataset:** *[Pending Phase 7 publishing]*
- **Resume / Portfolio / LinkedIn:** *[Placeholder — add resume / LinkedIn URL]*
