# Local dataset sources — 11 November 2026

Both selected raw CSVs are now present. Replacement diabetes file verified against notebook schema and counts. Kaggle version and download date remain unknown; SHA-256 hashes pin the received bytes, not a verified Kaggle release.

| Task | Selected Kaggle identifier | Local file | Rows / columns |
|---|---|---|---|
| Cardiovascular | sulianova/cardiovascular-disease-dataset | data/raw/cardiovascular/cardio_train.csv | 70000 / 13 |
| Diabetes | alexteboul/diabetes-health-indicators-dataset | data/raw/diabetes/diabetes_binary_health_indicators_BRFSS2015.csv | 253680 / 22 |

Cardiovascular is semicolon-separated, target cardio: 0=35021, 1=34979; 24 duplicate rows ignoring id. Diabetes target Diabetes_binary: 0=218334, 1=35346; 24206 exact duplicate rows. Both have zero empty/nonfinite numeric cells. Hashes and exact columns are saved in results/raw_data_audit.json. Clinical category semantics still require original data-dictionary verification.

Earlier intake contained the balanced 5050split diabetes variant (70692 rows); user replaced it with the selected full binary file. Do not use balanced-variant results as equivalent benchmarks.

Both raw files are ignored by Git, confirmed with git check-ignore. Existing processed files/results remain unchanged. Raw-file availability blocker is resolved. Separate revised grouped train/validation/test data and training-only scaler JSON are now generated under data/processed/revised_v1/; see experiment-protocol.md and results/revised_data_verification.json.

## Source metadata check — 4 December 2026

Read from the Kaggle API dataset metadata (`https://www.kaggle.com/api/v1/datasets/view/<owner>/<dataset>`). The HTML dataset pages and the diabetes author's cleaning notebook returned only their titles, so they could not be read.

| Dataset | Published versions | Stated target definition |
|---|---|---|
| sulianova/cardiovascular-disease-dataset | One: version 1, "Initial release", 2019-01-20 | `cardio`: "Presence or absence of cardiovascular disease", binary. The 0/1 coding is not stated. |
| alexteboul/diabetes-health-indicators-dataset | One: version 1, "Initial release", 2021-11-08 | `Diabetes_binary`: "0 is for no diabetes, and 1 is for prediabetes or diabetes." Pregnancy-only diabetes is not mentioned for the binary file. In the separate `Diabetes_012` file, 0 is "no diabetes or only during pregnancy", 1 is "prediabetes" and 2 is "diabetes". |

What this establishes:

- Each dataset has only one published Kaggle version. The download date and version of the local files were still not recorded, and no Kaggle file hash was available to compare. The local files therefore remain pinned by SHA-256 only, not verified as version 1.
- The source description places prediabetes in **class 1** of `Diabetes_binary`. This is a statement in the description only. It has not been checked against the data or against the author's recoding of BRFSS `DIABETE3`, because the cleaning notebook was unreadable and the `Diabetes_012` file is not in this project. Where pregnancy-only diabetes falls in the binary file is not stated.
- The project uses `Diabetes_binary` exactly as distributed, with no remapping, so this question changes label interpretation only, not any saved result. Existing results, splits and partitions are unchanged.
- "revised_v1" in this repository names the project's split protocol. It is not a dataset release number.

Still to verify: compare the local diabetes file with `Diabetes_012` (class counts per category) or read the author's cleaning notebook, to confirm where prediabetes and pregnancy-only responses fall; confirm the `cardio` 0/1 coding from the original data dictionary.
