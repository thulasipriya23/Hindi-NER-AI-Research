# Hindi Named Entity Recognition (NER) on Naamapadam — Final Assessment Report

**Author:** B. Thulasi Priya
**Assessment:** AI Research Intern (Models, Data & Evals)
**Date:** December 20, 2026
**Status:** **Draft with verified results** — metrics that depend on the ongoing 10K validation download, final test inference, or Hub uploads are explicitly marked **`PENDING`**.

---

## Links & Artifacts

- **GitHub Repository:** https://github.com/thulasipriya23/Hindi-NER-AI-Research
- **Hugging Face Model (QLoRA Adapter):** https://huggingface.co/thulasipriyaa/hindi-ner-qlora *(verified public `HTTP 200`)*
- **Hugging Face Processed Dataset:** https://huggingface.co/datasets/thulasipriyaa/hindi-ner-processed *(verified public `HTTP 200`)*
- **Final Test Predictions (`predictions.jsonl`, 867 rows):** `PENDING` *(resumable CLI ready in `src/infer_ner.py`)*
- **Resume:** [Resume (Google Drive)](https://drive.google.com/file/d/1vCvnr9nXLtRZ8HUZFcPvcGa4xiVSGFpY/view?usp=sharing)

---

## 1. Executive Summary

This project fine-tunes [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (~1.54B parameters, Apache 2.0) using 4-bit NF4 QLoRA to extract named entities (`PER`, `ORG`, `LOC`) from Hindi sentences in strict JSON format (`{"entities": [{"text": "...", "type": "..."}]}`), starting from noisy machine-projected labels in [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam) (`hi`, CC0-1.0).

Key verified findings:
- **Critical Leakage Prevented:** Cross-split token-sequence auditing discovered **357 validation sentences overlapping with the 867-row held-out test set** (`41.2%` of the test set). Those 357 rows were excluded from `validation_model_selection` (`13,103` rows), and `690` overlapping training rows were removed from `train`.
- **Large Measured Gain Over Baseline:** On the 867-row held-out test set, zero-shot `Qwen/Qwen2.5-1.5B-Instruct` achieved **8.74% micro F1** with **79.82% invalid JSON** (`692 / 867`). The historical 20K QLoRA fine-tuning run achieved **65.96% micro F1** (**+57.22 percentage points**) with **0.69% invalid JSON** (`6 / 867`) and a 95% bootstrap CI of **63.27%–68.65%**.
- **Error Analysis Completed on 36 Real Examples:** Inspection of the first 1,064 validation predictions (`index: 0–1063`) revealed **output truncation causing invalid JSON on long multi-entity sentences** and **substantial gold-label noise** in machine-projected annotations (`reports/ERROR_ANALYSIS.md`).

---

## 2. Dataset & Audit (`ai4bharat/naamapadam`, `hi`)

### Split Sizes & Card Check
- Loaded split sizes match the dataset card: `train = 985,787`, `validation = 13,460`, `test = 867`.
- Direct inspection revealed issues not reflected in simple split counts:
  - Within-split extra duplicate rows: `22,613` (`train`), `5` (`validation`).
  - Invalid BIO sequences / transitions: `3,825` sentences (`5,513` transitions) in `train`; `56` sentences (`74` transitions) in `validation`.
  - Cross-split overlaps (normalized token-sequence level): `559` train–val, `16` train–test, **`357` val–test**.

### Cleaning Rules & Verified Counts (`src/data_cleaning.py`, `src/convert_to_json.py`)

| Metric | Count |
|---|---:|
| Original `train` rows | 985,787 |
| Removed `train` overlaps (`val`-only: 670, `val+test`: 20, `test`-only: 0) | 690 |
| Removed exact duplicates in `train` (kept first) | 22,482 |
| Empty / length-mismatch rows removed | 0 |
| **Final clean `train` rows (`train.jsonl`)** | **962,615** |
| BIO sentences repaired / total tags repaired | 3,729 / 5,369 |
| — `I-ORG -> B-ORG` | 3,706 |
| — `I-PER -> B-PER` | 1,263 |
| — `I-LOC -> B-LOC` | 400 |
| Original `validation` rows (`validation_original`) | 13,460 |
| Excluded `validation` rows (test overlap) | 357 |
| **Model-selection `validation` rows (`validation.jsonl`)** | **13,103** |
| **Held-out `test` rows (`test_gold.jsonl`)** | **867** |

Test labels were **never** inspected during analysis/cleaning or used for checkpoint/model selection.

---

## 3. Model Selection & Configuration

- **Model ID:** `Qwen/Qwen2.5-1.5B-Instruct` (~1.54B parameters, `< 2B` limit, Apache 2.0).
- **Why chosen:** Strong instruction-following and structured JSON capability while fitting comfortably on a free-tier T4 GPU (15–16 GB VRAM) with 4-bit NF4 QLoRA.
- **Hindi tokenizer note:** Multilingual BPE handles Devanagari without `<unk>` collapse, though Indic scripts typically expand to more subword tokens per word than English. Exact average tokens per Hindi test sentence: **`PENDING`** (`python -m src.measure_cost --gold data/processed/jsonl/test_gold.jsonl`).
- **LoRA / QLoRA settings:** 4-bit NF4, `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj`, `epochs=1`, `lr=2e-4`, `per_device_batch_size=1`, `gradient_accumulation_steps=8`, `seed=42`.
- **Sequence length note:** `configs/config.yaml` defaults to `max_seq_length: 512`; `notebooks/Hindi_NER_QLoRA_FineTuning.ipynb` overrides this to `MAX_LENGTH = 1152` to avoid truncating chat-formatted Hindi prompts and JSON targets.

---

## 4. Evaluation Methodology & Scoring Rules

- **Primary scorer:** `src/evaluate_ner.py` (occurrence-aware exact `(text, type)` multiset matching via `collections.Counter`).
- **Legacy baseline scorer:** `src/evaluate_baseline.py` (uses `set()` deduplication per sentence; preserved unchanged for baseline provenance).
- **Strict JSON validation:** Output must parse as a JSON object with `"entities"` list of dicts containing non-empty string `"text"` and `"type"` in `{"PER", "ORG", "LOC"}`. Invalid outputs are counted and scored as `[]`.
- **Variance:** Sentence-level percentile bootstrap confidence intervals (`2,000` resamples, `seed=42`, `95%` CI) via `src/bootstrap_ner.py`.

---

## 5. Results Comparison

### Test Split (`n = 867`) — Zero-Shot Baseline vs. 20K QLoRA

| Entity Type | Zero-Shot Baseline (P / R / F1) | 20K QLoRA* (P / R / F1) | F1 Change |
|---|---:|---:|---:|
| `PER` | 24.08% / 5.92% / 9.50% | 80.62% / 66.92% / 73.14% | +63.64 pp |
| `ORG` | 24.67% / 7.30% / 11.26% | 51.35% / 59.96% / 55.32% | +44.06 pp |
| `LOC` | 15.15% / 3.33% / 5.46% | 61.10% / 74.33% / 67.07% | +61.61 pp |
| **Overall Micro** | **21.78% / 5.47% / 8.74%** | **64.565% / 67.410% / 65.957%** | **+57.22 pp** |
| **TP / FP / FN** | `103` / `370` / `1,781` | `1,270` / `697` / `614` | `+1,167` TP |
| **Invalid JSON** | `692 / 867` (**79.82%**) | `6 / 867` (**0.69%**) | **-79.13 pp** |
| **95% Bootstrap CI (Micro F1)** | — | **63.27% – 68.65%** | Lower bound `+54.53 pp` above baseline |

*\*Historical 20K run logged in `reports/QLORA_20000_EVALUATION.md`; checkpoints and raw prediction JSONL are not stored locally.*

### 10K QLoRA Ablation (`10,000` examples, matched core hyperparameters)
- **Training loss:** ~`0.074838`
- **Validation loss:** ~`0.078576`
- **Training runtime:** `4,949 seconds`
- **Validation entity-level P / R / F1, JSON validity & 95% CI:** **`PENDING`** (download running)
- **Test entity-level P / R / F1, JSON validity & 95% CI (`outputs/predictions.jsonl`):** **`PENDING`** (run `src/infer_ner.py` after download completes)

### Cost Metrics
- **Zero-shot baseline T4 inference time (`n=867`):** `39 minutes 12 seconds`
- **Average tokenizer tokens per Hindi test sentence:** **`PENDING`** (`python -m src.measure_cost`)
- **Fine-tuned GPU inference time (`n=867`):** **`PENDING`**

---

## 6. Error Analysis (`36` Genuine Categorized Examples)

Full verbatim examples are documented in [`reports/ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md) (sampled from `index: 0–1063` of the 10K validation predictions):

- **Invalid JSON (truncated outputs): 6 examples** (`index: 13, 67, 186, 359, 394, 419`) — long sentences with 8–27 entities cut off mid-JSON. **Fix:** Increase `max_new_tokens` to `512–768` and consider constrained decoding.
- **Gold-label noise: 8 examples** (`index: 28, 44, 56, 63, 110, 198, 278, 734`) — machine-projected gold errors such as `"सोनम कपूर और" (PER)`, `"डॉ" (LOC)`, `"यह" (ORG)`, `"में" (PER)`, `"के" (ORG)`, or missed real entities (`शाह`, `पीटीआई`).
- **Wrong entity type: 6 examples** (`index: 20, 22, 24, 188, 218, 303`) — e.g., `पंकज` (`PER → LOC`), `मिज़ोरम` (`LOC → ORG`), `नेहरू विज्ञान केंद्र` (`LOC → ORG`).
- **Boundary errors: 6 examples** (`index: 8, 17, 117, 128, 134, 212`) — truncated multi-word spans, inconsistent honorifics (`श्री`), and split hyphenated/company names.
- **Missed entities (FN): 5 examples** (`index: 9, 73, 139, 482, 538`) — e.g., `हॉटस्टार`, `नेटफ्लिक्स`, `फेसबुक`, `हार्दिक`.
- **False positives (spurious): 5 examples** (`index: 1, 4, 7, 42, 135`) — e.g., `लॉस`, `टारगेट`, `दिनदहाड़े`, `गम`, `गुस्से`.

*Full-file aggregate error counts & confusion matrix: **`PENDING`** (`python -m src.error_analysis`).*

---

## 7. What Did Not Work, Limits Hit & What Was Tried

1. **Google Colab free-tier GPU quota interruption (`1,549 / 2,500` steps):** Free-tier GPU limits terminated an earlier 20K run before saving a checkpoint. *What was tried:* Switched to Google Drive checkpointing, ran a 10K ablation (`4,949s` completed), and created resumable inference (`src/infer_ner.py`) that saves every row immediately with `--backup-path`.
2. **Zero-shot JSON prompting (`79.82%` invalid):** Untuned `Qwen/Qwen2.5-1.5B-Instruct` struggled with valid JSON, Devanagari span copying, and inference speed (`39m 12s`). *What was tried:* 4-bit NF4 QLoRA fine-tuning reduced invalid JSON to `0.69%` (`6 / 867`) on the 20K run.
3. **Output truncation on long multi-entity sentences:** Low `max_new_tokens` caused mid-JSON cutoffs on sentences with 8–27 entities (`index: 13, 67, 186, 359, 394, 419`). *What was tried:* Raised default `--max-new-tokens` to `512` in `src/infer_ner.py`.
4. **Noisy machine-generated labels:** Residual semantic noise remains in `ai4bharat/naamapadam` (`hi`) even after BIO repair.
5. **Memory & storage limits:** Large processed JSONL files and weights are kept out of Git and hosted on Google Drive / Hugging Face (`thulasipriyaa/hindi-ner-processed` and `thulasipriyaa/hindi-ner-qlora`).

---

## 8. Next Steps (One More Week & Bigger GPU)

1. Scale fine-tuning to `50K–100K+` clean rows across 2–3 random seeds to measure training variance.
2. Hand-label 100 validation sentences to quantify machine-label noise by type (`PER`/`ORG`/`LOC`), prioritizing `ORG` (`55.32%` F1).
3. Enforce constrained JSON decoding at inference time.
4. Train an encoder baseline (`MuRIL` or `IndicBERT`) on the same cleaned split for accuracy/speed/cost comparison.
5. Run cross-lingual transfer (another Naamapadam language) and English retention (CoNLL-2003) checks.

---

## 9. References & Tools Used

- **Dataset:** Mhaske et al. (2023), *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages* (ACL 2023) — https://huggingface.co/datasets/ai4bharat/naamapadam
- **Base Model:** Qwen Team — https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- **Libraries:** `datasets`, `transformers`, `peft`, `bitsandbytes`, `trl`, `accelerate`, `huggingface_hub`, `pytest`, `seqeval`.
- **AI / Coding Assistance:** Used **Antigravity** and **ChatGPT** for scaffolding CLI scripts (`src/`), unit tests (`tests/`), report formatting, and documentation review. All dataset choices, cleaning rules, training runs, and reported numbers were executed and verified by the author.
