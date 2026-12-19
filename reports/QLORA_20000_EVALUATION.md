# 20K QLoRA Fine-Tuning Evaluation Report

**Experiment:** 4-Bit QLoRA Fine-Tuning on 20,000 Training Examples (`20K QLoRA`)
**Project:** Hindi Named Entity Recognition (NER) on Naamapadam
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`
**Dataset:** `ai4bharat/naamapadam` (`hi` — Hindi configuration)
**Evaluation Split:** `867` held-out test sentences
**Status:** Historical 20K experiment metrics documented below; **local raw prediction/checkpoint artifacts are not archived in this repository** (see Section 5).

---

## 1. Experiment Configuration

The 20K QLoRA fine-tuning run used the following recorded training and evaluation settings:

| Parameter | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Dataset | `ai4bharat/naamapadam` (`hi`) |
| Training subset | `20,000` examples |
| Random seed | `42` |
| Epochs | `1` |
| Learning rate | `0.0002` |
| Per-device batch size | `1` |
| Gradient accumulation steps | `8` (effective batch size `8`) |
| Evaluation test sentences | `867` |

*Note: Training runtime and hardware details for the completed 20K run are not recorded in the verified repository artifacts and are intentionally omitted rather than inferred.*

---

## 2. Test-Set Evaluation Results (`867` Sentences)

### Overall Micro-Averaged Metrics

| Metric | Value |
|---|---:|
| **Micro Precision** | **64.565%** |
| **Micro Recall** | **67.410%** |
| **Micro F1-Score** | **65.957%** (`65.96%`) |
| True Positives (`TP`) | `1,270` |
| False Positives (`FP`) | `697` |
| False Negatives (`FN`) | `614` |

### Per-Entity Type Metrics (`PER`, `ORG`, `LOC`)

| Entity Type | Precision | Recall | F1-Score | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| `PER` | 80.62% | 66.92% | 73.14% | 520 | 125 | 257 |
| `ORG` | 51.35% | 59.96% | 55.32% | 304 | 288 | 203 |
| `LOC` | 61.10% | 74.33% | 67.07% | 446 | 284 | 154 |
| **Overall Micro** | **64.565%** | **67.410%** | **65.957%** | **1,270** | **697** | **614** |

### JSON Output Validity

| Metric | Value |
|---|---:|
| Total test sentences | `867` |
| **Valid JSON predictions** | **`861`** |
| **Invalid JSON predictions** | **`6`** (`0.69%` invalid) |

---

## 3. Bootstrap Confidence Interval Analysis

Sentence-level bootstrap resampling was performed over the `867` held-out test sentences with the following parameters:

- **Resamples:** `2,000`
- **Random seed:** `42`
- **Confidence level:** `95%`
- **Overall Micro F1 95% Confidence Interval:** **`63.27% – 68.65%`** (around the `65.96%` point estimate)

*(Per-entity confidence intervals are not included here because only the overall micro F1 bootstrap interval is recorded for this run.)*

---

## 4. Comparison Against Zero-Shot Baseline

Baseline figures are taken from the verified local evaluation file `outputs/baseline/baseline_evaluation.json` (documented in `reports/BASELINE_EVALUATION.md`).

| Metric | Zero-Shot Baseline | 20K QLoRA Fine-Tuned | Change |
|---|---:|---:|---:|
| **Overall Micro F1** | **8.74%** | **65.96%** (`65.957%`) | **+57.22 percentage points** |
| Micro Precision | 21.78% | 64.565% | +42.79 pp |
| Micro Recall | 5.47% | 67.410% | +61.94 pp |
| `PER` F1 | 9.50% | 73.14% | +63.64 pp |
| `ORG` F1 | 11.26% | 55.32% | +44.06 pp |
| `LOC` F1 | 5.46% | 67.07% | +61.61 pp |
| True Positives (`TP`) | 103 | 1,270 | +1,167 |
| False Positives (`FP`) | 370 | 697 | +327 |
| False Negatives (`FN`) | 1,781 | 614 | -1,167 |
| Valid JSON predictions | 175 / 867 | 861 / 867 | +686 |
| Invalid JSON rate | 79.82% (`692`) | 0.69% (`6`) | -79.13 pp |

Fine-tuning on `20,000` structured Hindi NER examples improved overall micro F1 by **57.22 percentage points** (`8.74%` to `65.96%`) and reduced JSON formatting failures from `79.82%` (`692` invalid outputs) to `0.69%` (`6` invalid outputs). Across entity categories, `PER` achieved the highest F1 (`73.14%`), followed by `LOC` (`67.07%`) and `ORG` (`55.32%`).

---

## 5. Local Repository State vs. Historical Experiment Artifacts

To maintain strict transparency regarding repository provenance, this section distinguishes between **historical 20K experiment outputs** and **files currently present in this local repository**:

### Currently Present Locally
- `outputs/baseline/baseline_evaluation.json` — Verified zero-shot baseline evaluation results.
- `reports/BASELINE_EVALUATION.md` — Zero-shot baseline evaluation report.
- `reports/PHASE3_DATA_PREPARATION.md` — Data preparation log, Phase 4 baseline summary, and earlier interrupted Colab QLoRA notes.
- `notebooks/Hindi_NER_QLoRA_FineTuning.ipynb` — Colab notebook containing the 20K QLoRA setup (saved outputs in the local notebook file end prior to a completed training run).
- `configs/config.yaml` — Central project configuration (`base_model_id`, `seed: 42`, LoRA defaults).
- `src/evaluate_ner.py` and `src/bootstrap_ner.py` — General-purpose occurrence-aware NER evaluation and sentence-level bootstrap CI scripts (with unit tests in `tests/`).

### Historical Experiment Results Not Archived Locally
- **LoRA adapter weights / checkpoints:** **Not archived in this repository.** `outputs/checkpoints/` contains only `.gitkeep`, and `.gitignore` excludes `outputs/checkpoints/*`, `*.safetensors`, `*.bin`, and `*.pt`.
- **20K QLoRA raw predictions & JSON evaluation files:** No 20K fine-tuned `predictions.jsonl`, evaluation JSON, bootstrap CI JSON, or training/validation loss log files are currently stored in `outputs/` locally.
- **Training runtime & hardware logs:** Not stored locally for the completed 20K run.
