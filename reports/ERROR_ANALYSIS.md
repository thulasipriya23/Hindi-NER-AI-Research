# Hindi NER Error Analysis Report

**Project:** Hindi Named Entity Recognition (NER) on Naamapadam (`ai4bharat/naamapadam`, `hi`)
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`
**Evaluation Methodology:** `src/evaluate_ner.py` (strict occurrence-aware entity-level matching)
**Status:** **TEMPLATE / PENDING SENTENCE-LEVEL INSPECTION** — Aggregate `TP`/`FP`/`FN` and JSON validity counts are available for the zero-shot baseline and historical 20K QLoRA run; categorized sentence-level error examples (`>= 30`) and per-cause error counts are **`NOT YET AVAILABLE`** (raw fine-tuned predictions are not stored locally, and 10K validation inference is still running).

---

## 1. Objective and Evaluation Methodology

### Objective
This report provides a structured framework to diagnose and categorize model errors on Hindi Named Entity Recognition (`PER`, `ORG`, `LOC`) once prediction JSONL files are available for local sentence-level inspection. It strictly separates **measured aggregate metrics**, **qualitative observations**, and **unmeasured error-category breakdowns** pending inspection.

### Evaluation Methodology (`src/evaluate_ner.py`)
1. **Input Alignment:** Prediction records (`{"tokens": [...], "prediction": "..."}`) and gold records (`{"tokens": [...], "target": "..."}`) are checked for equal record count and exact `tokens` sequence alignment.
2. **Strict JSON Schema Validation (`parse_entities_json`):** Each prediction string is parsed with `json.loads`. A prediction is valid only if:
   - The root value is a JSON object (`dict`) containing an `"entities"` key mapped to a `list`.
   - Each item in `"entities"` is a `dict` with a non-empty, non-whitespace string `"text"` (`isinstance(text, str)` and `bool(text.strip())`) and a `"type"` in `{"PER", "ORG", "LOC"}`.
   - Malformed JSON or schema violations increment `json_validity["invalid"]` and are scored as empty entity lists (`[]`), turning all gold entities on those sentences into false negatives (`FN`).
3. **Occurrence-Aware Strict Matching (`evaluate_records`):**
   - Entities are represented as `(text, type)` tuples and matched per sentence using `collections.Counter` multisets (`pred_counts & gold_counts` -> `TP`, `pred_counts - gold_counts` -> `FP`, `gold_counts - pred_counts` -> `FN`).
   - Repeated identical `(text, type)` entities within a sentence are preserved by multiplicity rather than deduplicated into a `set`.
   - No partial credit is given for overlapping spans, whitespace/punctuation mismatches, script differences, or mismatched entity types.
   - *(Provenance note: The zero-shot baseline in `outputs/baseline/baseline_evaluation.json` was originally scored with `src/evaluate_baseline.py` using per-sentence `set()` matching; future local evaluations and re-evaluations use `src/evaluate_ner.py`.)*

---

## 2. Entity Types: `PER`, `ORG`, `LOC`

The task targets three entity types (with non-entity tokens excluded from extracted JSON):

| Tag | Entity Type | Measured Baseline (`TP` / `FP` / `FN` / `F1`) | Measured 20K QLoRA (`TP` / `FP` / `FN` / `F1`)* | 10K QLoRA Validation |
|---|---|---:|---:|---:|
| `PER` | Person names | `46` / `145` / `731` / `9.50%` | `520` / `125` / `257` / `73.14%` | `NOT YET AVAILABLE` |
| `ORG` | Organization names | `37` / `113` / `470` / `11.26%` | `304` / `288` / `203` / `55.32%` | `NOT YET AVAILABLE` |
| `LOC` | Location names | `20` / `112` / `580` / `5.46%` | `446` / `284` / `154` / `67.07%` | `NOT YET AVAILABLE` |
| **Overall Micro** | All 3 types combined | `103` / `370` / `1,781` / `8.74%` | `1,270` / `697` / `614` / `65.957%` | `NOT YET AVAILABLE` |

*\*Baseline metrics are from `outputs/baseline/baseline_evaluation.json`; 20K QLoRA metrics are from `reports/QLORA_20000_EVALUATION.md` (historical run; raw predictions not stored locally).*

---

## 3. False Positives

A **False Positive (`FP`)** occurs under `src/evaluate_ner.py` whenever a valid JSON prediction contains an entity `(text, type)` instance exceeding the multiplicity of that exact `(text, type)` in the gold reference (`pred_counts - gold_counts`).

- **Measured Aggregate Counts:**
  - **Zero-Shot Baseline:** `370` total `FP` (`PER`: `145`, `ORG`: `113`, `LOC`: `112`).
  - **20K QLoRA:** `697` total `FP` (`PER`: `125`, `ORG`: `288`, `LOC`: `284`). Notably, `ORG` (`51.35%` precision) and `LOC` (`61.10%` precision) account for `572` of the `697` false positives in the 20K run.
  - **10K QLoRA:** `NOT YET AVAILABLE`.
- **Qualitative Observation (Baseline):** `reports/PHASE3_DATA_PREPARATION.md` notes *"Non-entity words predicted as entities"* among observed zero-shot errors.
- **Disaggregated FP Sub-Type Counts (Spurious non-entity vs. wrong type vs. boundary mismatch vs. duplicate over-prediction):** **`NOT YET MEASURED`** (`NOT YET AVAILABLE` until prediction JSONL records are inspected).

| FP Sub-Category | Zero-Shot Baseline Count | 20K QLoRA Count | 10K QLoRA Count |
|---|---:|---:|---:|
| Non-entity span tagged as entity | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |
| Type confusion (correct span, wrong type) | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |
| Boundary / span mismatch | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |
| Over-predicted duplicate occurrence | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |

---

## 4. False Negatives

A **False Negative (`FN`)** occurs under `src/evaluate_ner.py` whenever a gold `(text, type)` instance is missing from the valid predicted multiset (`gold_counts - pred_counts`), including all gold entities on sentences where the model produced invalid JSON.

- **Measured Aggregate Counts:**
  - **Zero-Shot Baseline:** `1,781` total `FN` (`PER`: `731`, `ORG`: `470`, `LOC`: `580`; overall recall `5.47%`).
  - **20K QLoRA:** `614` total `FN` (`PER`: `257`, `ORG`: `203`, `LOC`: `154`; overall recall `67.410%`).
  - **10K QLoRA:** `NOT YET AVAILABLE`.
- **Disaggregated FN Sub-Type Counts (Missed due to invalid JSON vs. omitted in valid JSON vs. wrong type/boundary/script):** **`NOT YET MEASURED`** (`NOT YET AVAILABLE`).

| FN Sub-Category | Zero-Shot Baseline Count | 20K QLoRA Count | 10K QLoRA Count |
|---|---:|---:|---:|
| Missed due to invalid JSON prediction | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |
| Omitted entity in valid JSON prediction | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |
| Missed due to wrong type / boundary / script mismatch | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |
| Under-predicted duplicate occurrence | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |

---

## 5. Incorrect Entity Classifications

Incorrect entity classifications occur when the model predicts the exact entity `text` span from the gold sentence, but assigns the wrong entity `type` among `PER`, `ORG`, and `LOC` (for example, confusing an organization with a location or a person with an organization). Under strict `(text, type)` matching, each such error produces both one `FP` (for the predicted type) and one `FN` (for the gold type).

- **Qualitative Observation (Baseline):** `reports/PHASE3_DATA_PREPARATION.md` explicitly lists *"Incorrect entity classifications"* among observed zero-shot baseline errors.
- **Measured Confusion Matrix (`PER` / `ORG` / `LOC` swap counts):** **`NOT YET MEASURED`** (`NOT YET AVAILABLE` for Baseline, 20K QLoRA, and 10K QLoRA).

| Confusion Pair (Gold -> Predicted) | Zero-Shot Baseline | 20K QLoRA | 10K QLoRA |
|---|---:|---:|---:|
| `PER` -> `ORG` / `LOC` | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |
| `ORG` -> `PER` / `LOC` | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |
| `LOC` -> `PER` / `ORG` | `NOT YET MEASURED` | `NOT YET MEASURED` | `NOT YET AVAILABLE` |

---

## 6. Entity Boundary and Exact-Match Errors

Under `src/evaluate_ner.py`, an entity match requires an **exact** character-level string match on `text` and an exact match on `type`. Any discrepancy causes simultaneous `FP` and `FN` penalties:

- **Potential Boundary / Exact-Match Failure Modes (Unmeasured Template Categories):**
  - Partial span truncation or over-extension (e.g., including or dropping titles, honorifics, suffixes, or postpositions).
  - Splitting a multi-token entity into separate spans or merging adjacent entities.
  - Script or surface-form drift (e.g., transliteration, punctuation attachment, or spacing differences relative to tokenized gold text).
- **Qualitative Observation (Baseline):** `reports/PHASE3_DATA_PREPARATION.md` reports *"English transliteration instead of Hindi text"* for the zero-shot baseline, which fails exact string matching against Hindi gold spans. Entity-boundary errors specifically have **not** been measured or documented in any source report yet.
- **Measured Counts:** **`NOT YET MEASURED`** (`NOT YET AVAILABLE` until sentence-level alignment inspection is performed on saved prediction JSONL files).

---

## 7. Invalid JSON Predictions

Under `src/evaluate_ner.py`, any prediction that fails `json.loads` or fails schema validation (`dict` with `"entities"` list of dicts containing non-empty string `"text"` and `"type"` in `{"PER", "ORG", "LOC"}`) is counted as invalid JSON and treated as predicting `[]`.

- **Measured Aggregate Counts:**
  - **Zero-Shot Baseline:** `692` invalid / `867` total (`79.82%` invalid; `175` valid).
  - **20K QLoRA:** `6` invalid / `867` total (`0.69%` invalid; `861` valid).
  - **10K QLoRA:** `NOT YET AVAILABLE`.
- **Qualitative Observation (Baseline):** `reports/PHASE3_DATA_PREPARATION.md` records *"Incomplete or malformed JSON output"* among observed zero-shot errors.
- **Disaggregated Invalid-JSON Failure Modes (e.g., syntax truncation vs. markdown code fences vs. invalid schema/type keys vs. empty string):** **`NOT YET MEASURED`** (`NOT YET AVAILABLE`).

---

## 8. Common Hindi NER Challenges

Based on the project setup (`README.md`) and Phase 2–3 dataset analysis (`reports/PHASE3_DATA_PREPARATION.md`), key domain challenges in Hindi NER on `ai4bharat/naamapadam` include:

1. **Absence of Capitalization Cues:** Unlike English, Devanagari script has no uppercase/lowercase distinction to signal proper nouns, increasing ambiguity between common nouns/adjectives and `PER`/`ORG`/`LOC` names.
2. **Rich Morphology & Case/Postposition Attachment:** Hindi inflections, compound names, and surrounding postpositions can complicate exact span boundary detection.
3. **Training Label Noise in Projected Corpora:** Phase 2–3 analysis on `ai4bharat/naamapadam` (`hi`) documented `3,825` invalid BIO training sentences (`5,513` invalid BIO transitions, with `5,369` BIO tags repaired after deduplication/overlap removal in `962,615` clean training sentences), reflecting noise inherent to automatically projected annotations.
4. **Domain Ambiguity Between `ORG` and `LOC`:** Institutions, government ministries, teams, and place-named organizations frequently share geographical tokens (note that in the 20K QLoRA results, `ORG` has the lowest F1 at `55.32%` and precision at `51.35%`, though the exact confusion rate with `LOC` is not yet measured).
5. **Cross-Split Overlap Risk (Mitigated in Phase 3):** Raw `validation` contained `357` sentences overlapping with `test` (`41.2%` of the test set); excluding those into `validation_model_selection` (`13,103` rows) prevents optimistic validation distortion during checkpoint/ablation selection.

---

## 9. Error Examples

**Status:** **`NOT YET AVAILABLE`**

*(Per project verification rules, no synthetic or guessed error examples are included. Once raw prediction JSONL files are available locally, populate at least `30` real categorized sentence-level error examples below.)*

| # | Model / Split | Sentence (`tokens`) | Gold Entities | Predicted Output | Error Category | Notes |
|---|---|---|---|---|---|---|
| 1 | `NOT YET AVAILABLE` | `NOT YET AVAILABLE` | `NOT YET AVAILABLE` | `NOT YET AVAILABLE` | `NOT YET AVAILABLE` | `NOT YET AVAILABLE` |

---

## 10. Limitations and Future Improvements

### Current Limitations
1. **No Sentence-Level Prediction Files Locally:** Neither the baseline `baseline_predictions.jsonl` (archived on Google Drive) nor the 20K QLoRA `predictions.jsonl` is stored locally, preventing per-category counts (`FP`/`FN` sub-types, `PER`/`ORG`/`LOC` confusion matrix, boundary vs. exact-match counts) and concrete error examples at this stage.
2. **10K Ablation Validation Still Running:** 10K validation inference is running separately in Google Colab, so validation error behavior and 10K vs. 20K error comparisons are `NOT YET AVAILABLE`.
3. **Baseline vs. `src/evaluate_ner.py` Deduplication Difference:** `outputs/baseline/baseline_evaluation.json` was produced by `src/evaluate_baseline.py` (using `set()` deduplication per sentence and allowing empty `"text"` strings), whereas `src/evaluate_ner.py` enforces non-empty `"text"` and occurrence-aware `Counter` matching.

### Planned Next Steps (Once Predictions Are Archived Locally)
1. **Run `src/evaluate_ner.py` & `src/bootstrap_ner.py`** on archived validation/test prediction JSONL files for consistent occurrence-aware scoring and 95% confidence intervals.
2. **Build an Automated Error-Extraction Pass** over matched `(gold, prediction)` JSONL records to compute exact counts for:
   - Invalid JSON causes (syntax error vs. schema/type mismatch vs. empty output)
   - Span-exact type confusions (`PER`/`ORG`/`LOC` confusion matrix)
   - Partial/overlapping boundary mismatches vs. non-entity `FP` vs. omitted `FN`
   - Occurrence-count mismatches on repeated entities
3. **Populate Section 9** with at least `30` real categorized error examples from the inspected prediction files and summarize targeted remediation strategies (e.g., prompt/decoding constraints for remaining `0.69%` invalid JSON, or `ORG`-focused data/error review).
