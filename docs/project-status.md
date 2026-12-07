# Project status
## Held-out comparisons and dataset verification, 30 November 2026

Completed centralized, hospital-local, and sequential Flower FedAvg FNN
comparisons for cardiovascular disease and both diabetes representations.
Each result contains a shared held-out test comparison with five models,
validation-selected checkpoints, and validation-selected thresholds for
diabetes. The dashboard now presents all three comparisons and their
round histories. The earlier cardiovascular-only smoke run remains available.

Version 1 of both Kaggle releases matched the audited local files by SHA-256.
The bundled diabetes CSVs verify that prediabetes belongs to binary class 0.
The revised split verification passed again for all representations.
See [dataset sources](dataset-sources.md) and the [comparison protocol](experiment-protocol.md).


| Task | Centralized test ROC-AUC / F1 | FedAvg test ROC-AUC / F1 |
| --- | --- | --- |
| [Cardiovascular](../results/revised_v1/matched_fnn/cardiovascular/result.json) | 0.804 / 0.719 | 0.782 / 0.714 |
| [Diabetes, full](../results/revised_v1/matched_fnn/diabetes_full/result.json) | 0.806 / 0.463 | 0.804 / 0.463 |
| [Diabetes, reduced](../results/revised_v1/matched_fnn/diabetes_reduced/result.json) | 0.790 / 0.443 | 0.783 / 0.438 |

FedAvg held-out recall for diabetes was 0.618 with full features and 0.635
with reduced features. Precision was 0.370 and 0.334, respectively.
At the default threshold, full-feature FedAvg validation recall was 0.001 and
reduced-feature validation recall was 0.000. Validation-based threshold
selection raised these to 0.619 and 0.639 in these runs.

The separate network study repeats the FedAvg validation experiment with
three seeds and measures TCP payload traffic from three hospital processes.
It also checks transport privacy with server-authenticated TLS. The dashboard
shows the measured counts and the [research report](research-report.md) records
methods, results, and remaining limits.


## Notebook workflow and sequential FedAvg smoke — 19 November 2026

Added `notebooks/02_centralized_fnn.ipynb` and
`notebooks/03_federated_fnn_smoke.ipynb`, with local/Colab setup instructions in
`notebooks/README.md`. Both reuse the shared FNN. Colab itself has not been tested.
Centralized notebook reuses the existing verified training runner.

Executed cardiovascular smoke: all three complete revised hospital partitions,
two rounds, one local epoch per round, batch 256, seed 42/alpha 0.5. Sequential
clients reset Adam each round; Flower 1.28.0 FedAvg weights updates by sample count.
Artifacts: `results/revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/cardiovascular/`.
Saved model, participation, round validation metrics, hashes and versions. No test
evaluation, network transport or privacy mechanism. Plot display blocked the
headless checker after artifact saving; checker now uses Agg. A fresh full
notebook execution exited successfully and reproduced both round metrics.
Validation binary cross-entropy decreased from 0.726932 to 0.699499; this short
run is pipeline evidence, not evidence of competitive predictive performance.
Nine existing tests pass; `pip check` clean. Dependency snapshot refreshed.

Next: networked Flower orchestration, persisted-round dashboard integration and
matched local-only comparisons. Earlier statements that no Flower work exists
are superseded only for this sequential aggregation smoke, not a deployed system.

## Current status — shared FNN and centralized runs complete, 16 November 2026

Shared TensorFlow/Keras FNN and centralized runner implemented in `federated/model.py` and `scripts/train_centralized_fnn.py`. Defaults: 64/32 ReLU, dropout 0.3, Adam 0.001, 20 epochs, batch 256, seed 42; lowest validation-loss checkpoint, fixed threshold 0.5, separate test evaluation. Runs cover cardiovascular and both diabetes representations. Metadata/learning curves are tracked; checkpoints stay local/ignored. Existing output folders are protected.

All three centralized runs completed on CPU with TensorFlow 2.21.0/Keras 3.15.1. Results and learning curves: `results/revised_v1/fnn/{task}/result.json`; reloadable `model.keras` checkpoints remain local/ignored. Full suite: **9 passed, zero skipped**; `pip check` clean. Revised-data verification, saved checkpoint/code hashes, epoch selection, test counts and overwrite refusal verified. A dashboard cold-start timeout was resolved by increasing AppTest's default timeout from 3 to 30 seconds. Installed version snapshot updated in requirements-lock.txt. Earlier Week 1 notes saying FNN is unimplemented are historical and superseded.

| FNN held-out test | Selected epoch | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Cardiovascular | 19 | 0.733732 | 0.680265 | 0.716568 | 0.804465 |
| Diabetes full | 14 | 0.853162 | 0.122525 | 0.203334 | 0.807979 |
| Diabetes reduced | 19 | 0.849305 | 0.036187 | 0.068427 | 0.791198 |

Diabetes recall/F1 are lower than the matched revised Logistic Regression baselines at threshold 0.5; accuracy is insufficient evidence of improvement. No test-based tuning followed these results. Single-seed results are preliminary. Dashboard still displays Logistic Regression results. Next: three-client Flower/FedAvg smoke run using this shared model, then persisted rounds/dashboard integration and matched local-only comparisons. Flower/local-only/privacy remain unimplemented. Evaluation 1 remains **1 December 2026**.

## Current status — Week 1 exit criteria met, 11 November 2026

Audit, verified raw intake/revised preparation, three revised hospital partitions per disease, centralized baseline runs and a locally launching dashboard connected to real revised saved outputs are complete. Earlier pending/blocked notes below are historical and superseded. Evaluation 1 remains **1 December 2026**. This is Week 1 prototype preparation, not a completed federated system.

- Revised training-only manifests: `results/revised_partition_summary.json`; cardio A/B/C 10881/11908/21126, diabetes 16101/106296/24467. Seed 42/alpha 0.5 unchanged. Severe cardio skew is documented in protocol/UI.
- Dependencies installed in .venv; `pip check` passes. Python 3.12.4, numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, Streamlit 1.67.0. Full installed version snapshot: `requirements-lock.txt`.
- Three revised fixed Logistic Regression runs completed without convergence failure. Validation/test metrics, hashes, model configuration and versions saved under `results/revised_v1/`; historical baseline outputs preserved.
- Dashboard loads revised summaries/results. **7 tests pass, none skipped**, including actual Streamlit selections/values/error states. Temporary local server health returned HTTP200/ok; server stopped afterward. Evidence `results/dashboard_smoke.json`.

| Revised test baseline | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Cardiovascular | 0.729942 | 0.660677 | 0.707683 | 0.796270 |
| Diabetes full | 0.851745 | 0.156860 | 0.244504 | 0.804241 |
| Diabetes reduced | 0.849915 | 0.115259 | 0.190219 | 0.785364 |

Limitations: exact Kaggle versions and original positive-label category semantics remain unverified; content-group isolation does not prove patient-level independence. Shared preprocessing is centrally fitted for simulation. Diabetes recall is low; keep test scores out of tuning. Legacy/new split scores are not matched comparisons.

Next five priorities: common FNN; three-client Flower/FedAvg smoke run; persisted rounds/status/participation connected to dashboard; matched centralized FNN/local-only comparisons; measured update bytes, proposal alignment and rehearsal. Flower/FNN/local-only/privacy are **not implemented**. No privacy guarantees or clinical readiness claimed.

## Latest completed step — revised preparation, 11 November 2026

Separate revised datasets now generated under ignored `data/processed/revised_v1/` using seed=42, group-aware approximately class-stratified 64/16/20 train/validation/test. Cardio rows: 43915/10978/13723; diabetes full and reduced: 146864/36716/45894. Retained cleaning counts match notebooks. Training-only scaling saved as JSON; raw source indices saved for traceability. Raw bytes pinned by SHA-256 (Kaggle release versions still unknown).

Independent saved-file verification passes: zero cross-split feature-vector overlap for cardiovascular, diabetes full and diabetes reduced; source index uniqueness, finite values, hashes, training mean/variance and diabetes representation alignment checked. Four unit tests pass, including conflicting-label grouping and held-out-value exclusion from scaler fitting. Overwrite refusal verified. All six legacy CSV hashes unchanged.

Evidence: `results/revised_data_summary.json`, `results/revised_data_verification.json`; methodology in experiment-protocol.md. Earlier notes saying revised generation is pending are historical and superseded. Revised partitions/baselines are **not yet generated**. Dashboard and existing hospital manifests still read legacy outputs. ML/Streamlit dependencies remain unavailable in .venv; this step ran using the standard library. Next: revised training-only hospital manifests, environment setup and comparable baselines, then FNN/Flower.

Audit date: 2026-11-11 (Asia/Karachi). Evaluation 1: **1 December 2026**, confirmed by team during audit; **20 days remaining**, so compress the four-week plan. Team also confirmed supervisor approval of the selected Kaggle datasets, replacing proposal Pima/Cleveland.

## Verified audit

- Baseline Git commit: `3697e80`. Initial working tree: untracked `.vscode/` and `docs/FYP_CODEX_MASTER_PLAN.md`; preserved. No AGENTS.md found. No existing status, architecture, protocol or weekly log.
- Both preprocessing notebooks contain code and saved execution outputs. Six processed CSVs are tracked. Raw CSVs are absent locally; history under raw paths contains text placeholders, not raw CSVs. Notebooks embed sample records; processed records are already in Git history. Do not add more records by default. Full history secret scanning was not performed.
- `scripts/cardio_baseline.py` and `scripts/diabetes_baseline.py` implement centralized Logistic Regression; three JSON results exist. Historical outputs are evidence of saved results, not proof of a run in this environment.
- `federated/` and hospital data folders are empty scaffolding. No FNN, Flower client/server, local-only baselines, round history, communication measurement or privacy implementation exists.
- `carefl_prototype.html` is an explicitly labelled synthetic demo with Pima/Cleveland profiles, unrelated to the selected dataset schemas. It is not connected to backend results.
- System Python 3.12 has an unusable pandas installation (numpy/dateutil missing); sklearn, Flower, TensorFlow, torch and Streamlit absent at audit start. requirements.txt contains data/baseline dependencies only, with no version pins.
- Proposal DOCX text inspected: it still names Pima/Cleveland, min-max normalization, FNN hidden layers 64/32 with dropout 0.3, Adam 0.001, five local epochs and up to 100 rounds. These are proposed settings, not implemented. It promises ciphertext updates, DP and attack outcomes without implementation evidence, includes a stale 9 March 2026 deadline, and contradicts itself about individual versus three-person work. Citations/legal claims were not externally validated. README's incorrect UCI diabetes description was corrected.

## Data integrity evidence

Reproduce: `python scripts/audit_data.py`; detailed column lists, numeric types, label counts and SHA-256 hashes: `results/data_audit.json`.

| Representation | Train / test | Features | Train class 0 / 1 | Duplicate rows train / test | Shared unique complete rows |
|---|---:|---:|---:|---:|---:|
| Cardiovascular | 54892 / 13724 | 11 | 27731 / 27161 | 421 / 25 | 204 |
| Diabetes full | 183579 / 45895 | 21 | 155501 / 28078 | 7 / 0 | 3 |
| Diabetes reduced | 183579 / 45895 | 18 | 155501 / 28078 | 20163 / 1705 | 7017 |

All six CSVs have no empty or nonfinite numeric cells. Shared feature vectors: 313 cardio, 505 full diabetes, 8097 reduced diabetes. These are representation collisions, not proof that the same patient occurs in both splits. Nevertheless, evaluation independence needs investigation: cardio age rounding, diabetes BMI clipping and reduced feature projection occur after initial duplicate removal. Preserve legacy results; do not silently deduplicate/resplit or call these final leakage-free experiments.

## Three largest Evaluation 1 risks

1. Data/protocol integrity: overlap, no validation split, unavailable raw source/version and saved scalers. A validation split carved from already scaled training data would inherit validation statistics; resolve from raw data before model selection.
2. No end-to-end FNN/Flower/FedAvg run, no local comparison and initially broken Python environment. A month requires early small reproducible experiments.
3. Existing UI is demo-only; real hospital summaries, saved results, round status and documented rehearsal are required. Exact deadline/team ownership remain unconfirmed.

## Decisions required

- Team assignments and compressed schedule need reconfirmation (proposal lists Ayesha: data/models/FL, Fatima: environment/privacy/dashboard, Laiba: literature/integration/report).
- User approved separate revised splits from pinned raw data, grouping identical transformed feature vectors and adding validation, preserving legacy files. Raw files/version are unavailable, so regeneration remains blocked; do not infer original records from scaled CSVs.
- Confirm diabetes full as primary versus reduced sensitivity analysis; preserve both meanwhile.
- Define feasible privacy scope and threat model; currently not implemented. FL alone is not a privacy guarantee; this is an academic prototype, not clinical software.

## Priority order

Latest intake, 2026-11-11: raw cardiovascular CSV is now present (70000 x 13; expected schema). Received diabetes file is the **5050split** variant (70692 x 22, balanced classes), not the selected full binary file used by existing notebooks/baselines. Selected diabetes raw file is still missing. Do not silently switch variants or rename the balanced data. Source versions/download dates remain unknown; hashes and diagnostics saved in `results/raw_data_audit.json`, provenance in `docs/dataset-sources.md`. Both received CSVs are ignored. Earlier audit statements about absence describe the initial state.

Resolve raw-data provenance and overlap; finalize leakage-safe validation protocol; complete reproducible three-client alpha=0.5 simulation; connect real dashboard summaries; then implement and smoke-test FNN/Flower before scaling experiments. Week 1 additions and actual verification are recorded in weekly-log.md.

## Week 1 implementation after audit

- Completed deterministic alpha=0.5, seed=42 three-hospital provisional manifests for both diseases. Diabetes full/reduced row alignment verified. Manifests cover every training index exactly once, contain no test indices and do not duplicate records. Source hashes/class counts in `results/partition_summary.json`; manifests are ignored and regenerable.
- Cardiovascular A/B/C: 20593 / 9619 / 24680 rows. Diabetes A/B/C: 31755 / 118314 / 33510 rows. Class tables are available in saved summary and dashboard.
- Added `dashboard.py`, a read-only Streamlit hospital/server skeleton consuming actual saved artifacts. It labels integrity limitations, displays historical baseline metrics and marks local/FL/privacy unavailable. Launch verification outcome in weekly log; no real FL connection exists yet.
- Added two passing partition tests. No existing notebooks, CSVs, baseline code or historical result JSON were modified.
- Dashboard runtime verification **blocked**: dependency installation was interrupted during a slow download; launch command reports `No module named streamlit`. Syntax compilation passed, but Week 1 dashboard-launch exit criterion is not yet met. Install requirements in .venv and perform runtime interaction tests before marking complete.

Historical baseline metrics (saved artifacts; not rerun during initial audit):

| Representation | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Cardiovascular | 0.727485 | 0.669710 | 0.708632 | 0.791223 |
| Diabetes full | 0.851945 | 0.161989 | 0.250744 | 0.811317 |
| Diabetes reduced | 0.850398 | 0.117538 | 0.193753 | 0.792828 |

Diabetes test negatives are 38876/45895 (84.71%); accuracy alone is misleading. These scores do not demonstrate FL or clinical validity. Git all-history filename audit found processed CSVs, including older misspelled `cardivascular` paths, but no raw CSV filenames. No history rewrite was performed.

## Raw replacement verified — 11 November 2026

Both selected raw files now exist. Diabetes replacement has 253680 rows, 22 columns, target counts 218334/35346 and 24206 exact duplicates, matching saved notebook evidence. No empty/nonfinite numeric cells. Cardiovascular remains 70000 x 13. Raw availability blocker is resolved; Kaggle versions/download dates and positive-label source semantics remain unverified. SHA-256 evidence updated in results/raw_data_audit.json. Both files ignored by Git. Revised splits/scalers are not generated yet. Earlier intake blocker above is superseded.
