# Phase 3: Data Cleaning and Preparation

**Project:** Hindi Named Entity Recognition (NER)
**Dataset:** `ai4bharat/naamapadam`
**Configuration:** `hi`
**Status:** Data cleaning and JSONL conversion completed

## 1. Objective

The objective of Phase 3 was to prepare the Hindi NER dataset for model training while reducing duplicate examples, preventing train/validation/test leakage, repairing invalid BIO annotations, and converting entity annotations into the required JSON output format.

The test split was preserved for final evaluation and was not used for training or model selection.

## 2. Dataset Schema

The source dataset contains:

- `tokens`: Hindi sentence tokens.
- `ner_tags`: BIO entity labels.

The label mapping is:

| Label | Meaning |
|---|---|
| O | Outside any entity |
| B-PER | Beginning of a person entity |
| I-PER | Inside a person entity |
| B-ORG | Beginning of an organization entity |
| I-ORG | Inside an organization entity |
| B-LOC | Beginning of a location entity |
| I-LOC | Inside a location entity |

The required entity types are `PER`, `ORG`, and `LOC`.

## 3. Training Data Cleaning

The original training split contained 985,787 rows.

The cleaning pipeline applied the following operations:

1. Removed training examples whose token sequences overlapped with validation or test data.
2. Removed exact duplicate training examples, retaining the first occurrence.
3. Checked for empty examples and token/tag length mismatches.
4. Repaired invalid BIO transitions.
5. Preserved the original validation and test data separately.

### Training cleaning results

| Metric | Result |
|---|---:|
| Original training rows | 985,787 |
| Removed validation-only overlap | 670 |
| Removed validation-and-test overlap | 20 |
| Removed test-only overlap | 0 |
| Total overlap rows removed | 690 |
| Duplicate rows removed | 22,482 |
| Empty rows removed | 0 |
| Token/tag length mismatch rows removed | 0 |
| Final clean training rows | 962,615 |

The final training split contains 962,615 rows.

## 4. BIO Annotation Repair

Invalid BIO transitions were repaired to maintain valid entity boundaries.

For example, an `I-ORG` tag that appears without a valid preceding organization entity is changed to `B-ORG`.

### Repair results

| Metric | Result |
|---|---:|
| Training sentences checked | 962,615 |
| Sentences repaired | 3,729 |
| Total tags repaired | 5,369 |

Repairs by transition:

| Original tag | Repaired tag | Count |
|---|---|---:|
| I-ORG | B-ORG | 3,706 |
| I-LOC | B-LOC | 400 |
| I-PER | B-PER | 1,263 |
| **Total** | | **5,369** |

The repair process was applied to the cleaned training split.

A repair log was saved at:

`outputs/data_analysis/bio_repairs_log.jsonl`

## 5. Validation and Test Leakage Prevention

The original validation split contained 13,460 rows.

A total of 357 validation rows overlapped with test token sequences. These rows were excluded from model-selection validation.

| Split | Rows |
|---|---:|
| Original validation | 13,460 |
| Excluded due to test overlap | 357 |
| Model-selection validation | 13,103 |

Both validation versions were retained:

- `validation_original`
- `validation_model_selection`

The training cleaning process also removed 690 training rows that overlapped with validation and/or test token sequences.

The test split was preserved without modification.

**Test data was not used for training or checkpoint selection.**

## 6. BIO-to-JSON Conversion

The cleaned BIO-tagged dataset was converted into JSON Lines (JSONL) files.

Each record contains the original token list and a JSON target string.

Required output structure:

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

For sentences without entities:

```json
{
  "entities": []
}
```

Entity types are restricted to:

- `PER`
- `ORG`
- `LOC`

### JSONL conversion results

| Output file | Rows converted |
|---|---:|
| `train.jsonl` | 962,615 |
| `validation.jsonl` | 13,103 |
| `test_gold.jsonl` | 867 |

All three JSONL files were parsed and verified successfully.

Verified row counts:

- Training: 962,615 valid JSONL rows.
- Validation: 13,103 valid JSONL rows.
- Test gold: 867 valid JSONL rows.

The test gold file is reserved for final evaluation and is not used for training or model selection.

## 7. Output Locations

Processed dataset:

`data/processed/`

JSONL files:

`data/processed/jsonl/`

Cleaning summary:

`outputs/data_analysis/cleaning_summary.json`

BIO repair log:

`outputs/data_analysis/bio_repairs_log.jsonl`

Phase 2 data quality reports:

- `outputs/data_analysis/data_quality_report.json`
- `outputs/data_analysis/data_quality_report.md`

Conversion summary:

`data/processed/jsonl/conversion_summary.json`

The large processed dataset and JSONL files were backed up to Google Drive.

## 8. Automated Testing

The project test suite was executed locally using:

```powershell
python -m pytest tests/ -v
```

Verified result:

```text
12 passed in 18.83s
```

Test coverage includes:

- NER column detection and BIO tag decoding.
- BIO sequence validation and entity extraction.
- Duplicate, noise, and overlap analysis.
- BIO annotation repair.
- Training data cleaning and split preservation.
- JSONL conversion and schema validation.
- Token/tag length mismatch handling.
- Preservation of record order.

## 9. Limitations and Next Steps

Phase 3 data preparation is complete based on the verified cleaning, conversion, and testing outputs.

The following assessment tasks remain separate and are not claimed as completed:

1. Run the base-model zero-shot/few-shot baseline on the test set.
2. Select a suitable open model with fewer than 2 billion parameters and a compatible research-use license.
3. Fine-tune the model using LoRA or QLoRA.
4. Select checkpoints using model-selection validation only.
5. Evaluate the final model using entity-level precision, recall, and F1.
6. Perform error analysis, ablation, and inference-time measurements.
7. Publish the processed dataset and model artifacts.

No model-training or evaluation metrics are reported in this document because those experiments have not yet been completed.

## 10. Reproducibility

The cleaning configuration used:

- Dataset: `ai4bharat/naamapadam`
- Configuration: `hi`
- Random seed: `42`
- Cleaning batch size: `2000`

The cleaning pipeline was executed using:

```bash
python -m src.data_cleaning --config configs/config.yaml --batch-size 2000
```

The JSONL conversion pipeline was executed using:

```bash
python -m src.convert_to_json
```

The test suite can be executed using:

```bash
python -m pytest tests/ -v
```

**Phase 3 status: COMPLETED — Data cleaning, leakage-aware split preparation, BIO repair, JSONL conversion, and automated tests verified.**

## Phase 4: Baseline Model Evaluation

**Status: COMPLETED — Baseline inference and evaluation**

### 1. Model Details

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Parameters: Approximately 1.544 billion
- GPU: NVIDIA Tesla T4
- Test sentences: 867
- Inference time: 39 minutes 12 seconds
- Evaluation: Exact entity text and entity type matching.

### 2. Entity-Level Results

| Entity type | Precision | Recall | F1-score |
|---|---:|---:|---:|
| PER | 24.08% | 5.92% | 9.50% |
| ORG | 24.67% | 7.30% | 11.26% |
| LOC | 15.15% | 3.33% | 5.46% |
| **Overall micro** | **21.78%** | **5.47%** | **8.74%** |

### 3. JSON Validity

- Valid predictions: 175
- Invalid predictions: 692
- Invalid JSON percentage: 79.82%

Malformed predictions were treated as producing no entities during scoring.

### 4. Observed Errors

- Incorrect entity classifications.
- Non-entity words predicted as entities.
- English transliteration instead of Hindi text.
- Incomplete or malformed JSON output.

### 5. Output Files

- `baseline/baseline_predictions.jsonl`
- `baseline/baseline_evaluation.json`
- `src/evaluate_baseline.py`

### 6. Conclusion

The zero-shot base model achieved an overall micro F1-score of 8.74%. It also showed substantial difficulty producing valid JSON output. Fine-tuning and structured-output improvements are important next steps.

**Baseline evaluation is complete. Fine-tuning, final model evaluation, ablation experiments, and detailed error analysis remain pending.**

## Phase 5: QLoRA Fine-Tuning Progress

**Status: NOT COMPLETED — Interrupted by Google Colab GPU usage limits (no checkpoint saved)**

### 1. Model & Environment Details

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Model parameters: Approximately 1.548 billion
- GPU: NVIDIA Tesla T4
- Quantization: 4-bit NF4
- Training method: QLoRA with LoRA adapters
- Trainable parameters: 4,358,144 (0.2815%)

### 2. Dataset & Training Configuration

- Training subset: 20,000 examples
- Validation dataset: 13,103 examples
- Epochs: 1
- Batch size: 1
- Gradient accumulation steps: 8
- Learning rate: 0.0002

### 3. Run Progress & Interruption Details

- Training reached 1,549 of 2,500 steps (approximately 62%).
- Google Colab GPU usage limits interrupted the session before completion.
- No training checkpoint was saved.
- Fine-tuning is **NOT COMPLETED**.
- Final validation loss and trained adapter are **PENDING**.
