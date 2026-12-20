---
language:
  - hi
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags:
  - hindi
  - ner
  - named-entity-recognition
  - qlora
  - peft
  - lora
  - structured-output
  - json
datasets:
  - ai4bharat/naamapadam
library_name: peft
---

# Qwen2.5-1.5B-Instruct Hindi NER (QLoRA Adapter)

4-bit NF4 QLoRA adapter fine-tuned on [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (~1.54B parameters, Apache 2.0) to extract Hindi named entities (`PER`, `ORG`, `LOC`) in strict JSON format.

- **GitHub Repository:** https://github.com/thulasipriya23/Hindi-NER-AI-Research
- **Processed Dataset Repo (target):** https://huggingface.co/datasets/thulasipriyaa/hindi-ner-processed *(pending — returned `HTTP 401`, not yet publicly accessible)*
- **Hugging Face Adapter Repo:** https://huggingface.co/thulasipriyaa/hindi-ner-qlora *(verified public `HTTP 200`)*

## Output Format

Given a Hindi sentence, the model outputs:

```json
{"entities": [{"text": "वाशिंगटन", "type": "LOC"}, {"text": "रूसी व्यापार संघ", "type": "ORG"}]}
```

Sentences without entities output `{"entities": []}`.

## Training Configuration

| Parameter | 20K Run (Historical) | 10K Ablation Run (In Progress) |
|---|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` | `Qwen/Qwen2.5-1.5B-Instruct` |
| Method | 4-bit NF4 QLoRA (`PEFT`) | 4-bit NF4 QLoRA (`PEFT`) |
| Training examples | 20,000 | 10,000 |
| Random seed | 42 | 42 |
| Epochs | 1 | 1 |
| Learning rate | `2e-4` | `2e-4` |
| Batch size / Grad accum | `1` / `8` (effective `8`) | `1` / `8` (effective `8`) |
| Validation split | Leak-free `13,103` rows (`357` test overlaps removed) | Leak-free `13,103` rows |
| Training loss / Val loss | `[PENDING: archive log]` | `~0.074838` / `~0.078576` |
| Runtime | `[PENDING: archive log]` | `4,949 s` |

## Evaluation Results (Held-Out Test Split, `n = 867`)

Scored using exact `(text, type)` entity-level matching; malformed JSON predictions are treated as predicting `[]`.

| Entity Type | Zero-Shot Baseline F1 | 20K QLoRA F1 | Change |
|---|---:|---:|---:|
| `PER` | 9.50% | 73.14% | +63.64 pp |
| `ORG` | 11.26% | 55.32% | +44.06 pp |
| `LOC` | 5.46% | 67.07% | +61.61 pp |
| **Overall Micro** | **8.74%** (P: 21.78%, R: 5.47%) | **65.96%** (P: 64.57%, R: 67.41%) | **+57.22 pp** |
| Invalid JSON rate | **79.82%** (692 / 867) | **0.69%** (6 / 867) | **-79.13 pp** |

- **20K Overall Micro F1 95% Bootstrap CI** (`2,000` sentence-level resamples, seed `42`): **`63.27% – 68.65%`**.
- **Average tokenizer tokens per Hindi test sentence:** `[PENDING: run src/measure_cost.py]`
- **Fine-tuned test-split inference time:** `[PENDING: record on GPU]`

## How to Reproduce Test Scores

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

base_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_id = "thulasipriyaa/hindi-ner-qlora"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)
tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)
model.eval()
```

Score the resulting `predictions.jsonl` with:

```bash
python -m src.evaluate_ner --predictions outputs/predictions.jsonl --gold data/processed/jsonl/test_gold.jsonl --output outputs/test_evaluation.json
python -m src.bootstrap_ner --predictions outputs/predictions.jsonl --gold data/processed/jsonl/test_gold.jsonl --output outputs/test_bootstrap_ci.json
```

## Limitations

- Trained on a subset (`20,000` rows) of machine-projected `ai4bharat/naamapadam` Hindi labels; `ORG` remains the hardest class (`55.32%` F1).
- Free-tier GPU limits interrupted an earlier Colab run at step `1,549 / 2,500`; no checkpoint was saved from that attempt.
