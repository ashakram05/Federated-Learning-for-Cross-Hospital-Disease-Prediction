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

## Source metadata check — 4 December 2026

Read from the Kaggle API dataset metadata (`https://www.kaggle.com/api/v1/datasets/view/<owner>/<dataset>`). The HTML dataset pages and the diabetes author's cleaning notebook returned only their titles, so they could not be read.

| Dataset | Published versions | Stated target definition |
|---|---|---|
| sulianova/cardiovascular-disease-dataset | One: version 1, "Initial release", 2019-01-20 | `cardio`: "Presence or absence of cardiovascular disease", binary. The 0/1 coding is not stated. |
| alexteboul/diabetes-health-indicators-dataset | One: version 1, "Initial release", 2021-11-08 | `Diabetes_binary`: "0 is for no diabetes, and 1 is for prediabetes or diabetes." Pregnancy-only diabetes is not mentioned for the binary file. In the separate `Diabetes_012` file, 0 is "no diabetes or only during pregnancy", 1 is "prediabetes" and 2 is "diabetes". |

The metadata description conflicts with the direct comparison above: it says
binary class 1 includes prediabetes, while the downloaded version 1 files show
all 4,631 prediabetes records in binary class 0. The project preserves the
downloaded file's labels without remapping.

What this establishes:

- Each dataset has only one published Kaggle version. The local CSVs were downloaded with version 1 requested and matched those extracted archives byte for byte by SHA-256. Kaggle did not provide a file hash for comparison.
- The source description places prediabetes in **class 1** of `Diabetes_binary`, but the version 1 file comparison places all prediabetes records in class 0. The author's cleaning notebook was unreadable, so the reason for this discrepancy is unknown.
- The project uses `Diabetes_binary` exactly as distributed, with no remapping, so this question changes label interpretation only, not any saved result. Existing results, splits and partitions are unchanged.
- "revised_v1" in this repository names the project's split protocol. It is not a dataset release number.

The direct comparison establishes the bundled diabetes label mapping. The
original source's intended recoding remains unclear. Confirm the `cardio` 0/1
coding from the original data dictionary.
