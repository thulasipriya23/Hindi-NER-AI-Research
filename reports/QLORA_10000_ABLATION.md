# 10K QLoRA Ablation Experiment Report

**Experiment:** 4-Bit QLoRA Fine-Tuning Ablation on 10,000 Training Examples (`10K QLoRA`)
**Project:** Hindi Named Entity Recognition (NER) on Naamapadam
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`
**Dataset:** `ai4bharat/naamapadam` (`hi` — Hindi configuration)
**Status:** **IN PROGRESS** — Training completed; **validation inference is still running separately in Google Colab**

---

## 1. Experiment Objective

This ablation experiment evaluates how reducing the fine-tuning subset size from `20,000` to `10,000` training examples affects Hindi Named Entity Recognition (`PER`, `ORG`, `LOC`) performance and structured JSON adherence for `Qwen/Qwen2.5-1.5B-Instruct` under matched core training hyperparameters (`seed = 42`, `epochs = 1`, `learning_rate = 0.0002`, `per_device_batch_size = 1`, `gradient_accumulation = 8`).

Strict split discipline is maintained: evaluation during the ablation uses the leak-free validation split (`validation.jsonl`), and the held-out `test` split is never used for model selection.

---

## 2. Training Configuration

| Parameter | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Dataset | `ai4bharat/naamapadam` (`hi`) |
| Training subset | `10,000` examples |
| Random seed | `42` |
| Epochs | `1` |
| Learning rate | `0.0002` |
| Per-device batch size | `1` |
| Gradient accumulation steps | `8` (effective batch size `8`) |
| Training runtime | `4,949 seconds` |

*Note: Hardware specifications and additional trainer logs beyond the parameters above are not archived in the local repository and are not inferred.*

---

## 3. Training and Validation Loss

Training of the 10K QLoRA adapter has completed with the following recorded loss and runtime metrics:

| Metric | Recorded Value |
|---|---|
| Training loss | ~`0.074838` |
| Validation loss | ~`0.078576` |
| Training runtime | `4,949 seconds` |

---

## 4. Validation Evaluation Metrics

**Status:** **NOT YET AVAILABLE** (Validation inference is still running separately in Google Colab.)

Once validation inference completes, the generated predictions JSONL file will be scored against `validation.jsonl` using `src/evaluate_ner.py` and `src/bootstrap_ner.py` to populate the fields below:

| Metric | Value |
|---|---|
| Validation sentences evaluated | `NOT YET AVAILABLE` |
| Micro Precision | `NOT YET AVAILABLE` |
| Micro Recall | `NOT YET AVAILABLE` |
| Micro F1-Score | `NOT YET AVAILABLE` |
| `PER` Precision / Recall / F1 | `NOT YET AVAILABLE` |
| `ORG` Precision / Recall / F1 | `NOT YET AVAILABLE` |
| `LOC` Precision / Recall / F1 | `NOT YET AVAILABLE` |
| Valid / Invalid JSON predictions | `NOT YET AVAILABLE` |
| 95% Bootstrap Confidence Intervals (`2,000` resamples, seed `42`) | `NOT YET AVAILABLE` |

---

## 5. Comparison with the 20K Experiment

**Status:** **NOT YET AVAILABLE** (Validation inference for the 10K ablation is still running; no performance comparison or relative ranking between the 10K and 20K models is claimed at this stage.)

| Metric / Aspect | 10K QLoRA (`10,000` examples) | 20K QLoRA (`20,000` examples) | Difference |
|---|---|---|---|
| Base model & seed | `Qwen/Qwen2.5-1.5B-Instruct`, seed `42` | `Qwen/Qwen2.5-1.5B-Instruct`, seed `42` | Matched |
| Core schedule (`epochs`, `LR`, `batch`, `grad_accum`) | `1`, `0.0002`, `1`, `8` | `1`, `0.0002`, `1`, `8` | Matched |
| Validation Micro P / R / F1 | `NOT YET AVAILABLE` | *(See test metrics in `reports/QLORA_20000_EVALUATION.md`)* | `NOT YET AVAILABLE` |
| Test Micro P / R / F1 | `NOT YET AVAILABLE` | `64.565%` / `67.410%` / `65.957%` | `NOT YET AVAILABLE` |
| JSON validity rate | `NOT YET AVAILABLE` | `861 / 867` valid (`0.69%` invalid) | `NOT YET AVAILABLE` |
| 95% Bootstrap CI (Overall Micro F1) | `NOT YET AVAILABLE` | `63.27% – 68.65%` | `NOT YET AVAILABLE` |

---

## 6. Limitations and Artifact Provenance

1. **Incomplete Inference Stage:** Validation inference for the 10K QLoRA model is currently running separately in Google Colab. No entity-level precision, recall, F1, JSON validity rate, or bootstrap confidence intervals are available yet.
2. **No Comparative Conclusions Yet:** Because validation (and any subsequent evaluation) metrics for the 10K model are not yet available, this report makes no claim as to whether the 10K model performs better or worse than the 20K model.
3. **Local Repository Provenance:**
   - **Present locally:** Evaluation and bootstrap scripts (`src/evaluate_ner.py`, `src/bootstrap_ner.py`), baseline evaluation (`outputs/baseline/baseline_evaluation.json`), baseline report (`reports/BASELINE_EVALUATION.md`), 20K evaluation report (`reports/QLORA_20000_EVALUATION.md`), and data preparation log (`reports/PHASE3_DATA_PREPARATION.md`).
   - **Not stored locally:** The 10K LoRA adapter weights, training/validation loss logs, and validation predictions JSONL are not archived in this local repository (`outputs/checkpoints/` contains only `.gitkeep`, and checkpoint weights are excluded via `.gitignore`).
