---
language:
  - hi
license: cc0-1.0
task_categories:
  - token-classification
  - text-generation
tags:
  - hindi
  - ner
  - named-entity-recognition
  - naamapadam
  - json
  - cleaned
source_datasets:
  - ai4bharat/naamapadam
size_categories:
  - 100K<n<1M
---

# Naamapadam Hindi NER (Cleaned & Leakage-Free, JSON Format)

Processed version of [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam) (`hi` config, CC0-1.0) built for structured JSON Named Entity Recognition (`PER`, `ORG`, `LOC`).

- **GitHub Repository:** https://github.com/thulasipriya23/Hindi-NER-AI-Research
- **Hugging Face Dataset Repo (target):** https://huggingface.co/datasets/thulasipriyaa/hindi-ner-processed *(status: pending upload verification)*

## Splits & Row Counts

| Split | Original Rows | Processed Rows | Notes |
|---|---:|---:|---|
| `train` | 985,787 | **962,615** | Overlap-removed, deduplicated, BIO-repaired |
| `validation_model_selection` | 13,460 | **13,103** | 357 test-overlapping sentences removed |
| `test` | 867 | **867** | Unmodified held-out benchmark (never used for training or model selection) |

## Output Format

Each row contains `tokens` (list of Hindi strings) and `target` (JSON string):

```json
{"entities": [{"text": "अरविंद कुमार", "type": "PER"}]}
```

Sentences with no entities use:

```json
{"entities": []}
```

## How This Dataset Was Built

All cleaning and conversion steps are reproducible via `src/data_analysis.py`, `src/data_cleaning.py`, and `src/convert_to_json.py` (random seed `42`):

1. **Cross-split overlap audit (token-sequence level):**
   - `train` vs. `validation`: **559** unique sentences
   - `train` vs. `test`: **16** unique sentences
   - `validation` vs. `test`: **357** unique sentences (`41.2%` of the test set)
2. **Leakage removal from `train`:** Removed **690** rows (`670` validation-only, `20` validation-and-test, `0` test-only). Test labels were **never** inspected or used to tune rules.
3. **Deduplication:** Removed **22,482** exact duplicate sentences in `train`, keeping the first occurrence.
4. **Structural checks:** Checked for empty sentences and token/tag length mismatches (**0** removed).
5. **BIO repair on `train`:** Repaired **5,369** invalid `I-X` transitions across **3,729** sentences (`I-ORG -> B-ORG`: `3,706`; `I-PER -> B-PER`: `1,263`; `I-LOC -> B-LOC`: `400`) while preserving valid `I-X` continuations.
6. **Leak-free validation split:** Excluded the **357** test-overlapping sentences from `validation` to create `validation_model_selection` (**13,103** rows). The original `validation` (**13,460** rows) and `test` (**867** rows) splits were preserved unmodified.
7. **BIO-to-JSON conversion:** Converted BIO tags into strict JSON strings over `{"PER", "ORG", "LOC"}`.

## Known Limitations

- Training and validation labels in `ai4bharat/naamapadam` are **machine-generated** (projected from English NER onto Hindi via word alignment) and still contain semantic label noise beyond invalid BIO transitions.
- Exact duplicate checks operate on normalized token sequences; near-duplicates may remain.

## Citation

- Mhaske et al. (2023). *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages.* ACL 2023. https://huggingface.co/datasets/ai4bharat/naamapadam
