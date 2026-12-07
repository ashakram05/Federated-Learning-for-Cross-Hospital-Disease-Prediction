# Local dataset sources — 11 November 2026

Both selected raw CSVs are now present. Replacement diabetes file verified against notebook schema and counts. The release and label checks below record the later verification.

| Task | Selected Kaggle identifier | Local file | Rows / columns |
|---|---|---|---|
| Cardiovascular | sulianova/cardiovascular-disease-dataset | data/raw/cardiovascular/cardio_train.csv | 70000 / 13 |
| Diabetes | alexteboul/diabetes-health-indicators-dataset | data/raw/diabetes/diabetes_binary_health_indicators_BRFSS2015.csv | 253680 / 22 |

Cardiovascular is semicolon-separated, target cardio: 0=35021, 1=34979; 24 duplicate rows ignoring id. Diabetes target Diabetes_binary: 0=218334, 1=35346; 24206 exact duplicate rows. Both have zero empty/nonfinite numeric cells. Hashes and exact columns are saved in results/raw_data_audit.json. See the label verification below for the bundled diabetes target.

Earlier intake contained the balanced 5050split diabetes variant (70692 rows); user replaced it with the selected full binary file. Do not use balanced-variant results as equivalent benchmarks.

Both raw files are ignored by Git, confirmed with git check-ignore. Existing processed files/results remain unchanged. Raw-file availability blocker is resolved. Separate revised grouped train/validation/test data and training-only scaler JSON are now generated under data/processed/revised_v1/; see experiment-protocol.md and results/revised_data_verification.json.

## Source release and diabetes target verification, 30 November 2026

Downloaded both public Kaggle archives with version 1 requested. The extracted
cardiovascular CSV and full binary diabetes CSV each matched the audited local
file byte for byte by SHA-256. The local download dates remain unknown. See the
[cardiovascular release](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset?datasetVersionNumber=1),
[diabetes release](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset?datasetVersionNumber=1),
and [local hash evidence](../results/raw_data_audit.json).

All 21 feature columns matched row for row between the version 1 binary and
three-class diabetes CSVs. Comparing the bundled labels gave these counts
before project preprocessing.

| Three-class category | Binary 0 | Binary 1 |
| --- | ---: | ---: |
| No diabetes or pregnancy-only diabetes | 213,703 | 0 |
| Prediabetes | 4,631 | 0 |
| Diabetes | 0 | 35,346 |

The positive binary label represents the bundle's diabetes category, derived
from self-reported survey responses. Prediabetes is included in binary class 0.
The [CDC 2015 BRFSS codebook](https://www.cdc.gov/brfss/annual_data/2015/pdf/CODEBOOK15_LLCP.pdf)
documents the original survey categories. The project preserves the bundled
binary mapping in both feature representations.
