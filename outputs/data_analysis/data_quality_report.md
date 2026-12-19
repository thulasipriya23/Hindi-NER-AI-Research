# Phase 2: Data & Label-Noise Analysis Report (`ai4bharat/naamapadam`, `hi`)

> **Status:** `NOT_YET_RUN` — No dataset statistics have been fabricated.
> Local command execution in this assistant environment failed (`powershell` executable not found in `%PATH%`), so `src/data_analysis.py` has not yet been executed against `ai4bharat/naamapadam` (`hi`).

## How to Generate the Real Report (Google Colab or Local Terminal)

Run the unit tests and the dataset analysis script:

```bash
pip install -r requirements.txt
pytest tests/test_data_analysis.py -v
python -m src.data_analysis --config configs/config.yaml
```

Running `python -m src.data_analysis` will automatically overwrite this file and `outputs/data_analysis/data_quality_report.json` with the exact verified schema, split counts, BIO tag distributions, invalid BIO transition counts, duplicate & cross-split overlap counts, >= 10 real suspicious training examples, and recommended cleaning rules.
