# Local dataset sources — 11 November 2026

Both selected raw CSVs are now present. Replacement diabetes file verified against notebook schema and counts. Kaggle version and download date remain unknown; SHA-256 hashes pin the received bytes, not a verified Kaggle release.

| Task | Selected Kaggle identifier | Local file | Rows / columns |
|---|---|---|---|
| Cardiovascular | sulianova/cardiovascular-disease-dataset | data/raw/cardiovascular/cardio_train.csv | 70000 / 13 |
| Diabetes | alexteboul/diabetes-health-indicators-dataset | data/raw/diabetes/diabetes_binary_health_indicators_BRFSS2015.csv | 253680 / 22 |

Cardiovascular is semicolon-separated, target cardio: 0=35021, 1=34979; 24 duplicate rows ignoring id. Diabetes target Diabetes_binary: 0=218334, 1=35346; 24206 exact duplicate rows. Both have zero empty/nonfinite numeric cells. Hashes and exact columns are saved in results/raw_data_audit.json. Clinical category semantics still require original data-dictionary verification.

Earlier intake contained the balanced 5050split diabetes variant (70692 rows); user replaced it with the selected full binary file. Do not use balanced-variant results as equivalent benchmarks.

Both raw files are ignored by Git, confirmed with git check-ignore. Existing processed files/results remain unchanged. Raw-file availability blocker is resolved. Separate revised grouped train/validation/test data and training-only scaler JSON are now generated under data/processed/revised_v1/; see experiment-protocol.md and results/revised_data_verification.json.
