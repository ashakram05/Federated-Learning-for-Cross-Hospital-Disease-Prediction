# Weekly log

## 2026-11-30 — Networked FedAvg and privacy checks

Implemented a localhost Flower server and three separate worker clients.
Completed nine two-round runs across three tasks and seeds 42, 43, and 44.
The relays recorded upload and download bytes per hospital. Verified process
IDs, client participation, manifest counts, and bidirectional byte totals.

Repeated full-feature diabetes seed 42 using TLS. The trusted handshake
negotiated TLS 1.3 and the default trust check rejected the certificate.
The TLS and unencrypted runs produced identical validation metrics.
All 60 fit replies across the ten runs passed the update schema check.
Added the network results to the dashboard and wrote the
[research report](research-report.md).

## 2026-11-30 — Matched cardiovascular and diabetes comparisons

Ran `python -m scripts.compare_fnn --output results/revised_v1/matched_fnn`.
Saved test results for fifteen models across cardiovascular, full diabetes and
reduced diabetes, including nine hospital-only and three FedAvg models.
Verified the frozen selections and checkpoint hashes, split hashes, test row
counts, and all thirty FedAvg rounds. Connected the dashboard to all three
comparisons and updated the evaluation guide.

Verified local raw bytes against Kaggle version 1 for both datasets and
cross-checked the binary diabetes labels against the three-class CSV. Revised
split verification, all nine unit tests, both notebook syntax checks,
dependency check and Streamlit HTTP 200 health check passed.


## 2026-11-16 — Shared FNN and centralized training completed

Added `federated/model.py` common Keras model factory, bounded-thread tf.data batching and inference; `scripts/train_centralized_fnn.py` verified revised-data runner with validation-loss checkpoint selection, protected output paths, local ignored checkpoints, separate held-out evaluation, learning curves and reproducibility metadata. Architecture follows proposal 64/32 ReLU/dropout0.3/Adam0.001; initial centralized budget is fixed at 20 epochs/batch256/seed42, with threshold0.5 and no class weighting or refit. Added model training/weight-exchange/reload/schema tests in tests/test_fnn.py. Added pinned TensorFlow requirement and updated README/protocol/architecture.

Completed saved-data verification (all hashes/indices/scaling checks; zero cross-split feature-vector overlap). First dashboard run hit the existing 3-second AppTest cold-start timeout; changed harness default to 30 seconds. Final `.venv\Scripts\python.exe -m unittest discover -s tests -v`: **9 passed, none skipped**, including FNN learning, identical seeded initialization, parameter exchange, checkpoint reload predictions, schema/nonfinite rejection and all prior tests. Dependency check: no broken requirements. Installed version snapshot updated; local wheel URL normalized to tensorflow==2.21.0 for portability.

Installation recovery: initial pip transfer stalled; two incomplete full-wheel downloads failed SHA-256 verification and were not installed. Downloaded official PyPI wheel in resumable HTTP ranges using a temporary helper under ignored .venv; complete 350945509-byte wheel matched published SHA-256 `27ba0682572b1e50a0db1ee74cfb787eafcfdb1b751bbbf401fed62fe32a92e0`. Installed successfully with TensorFlow2.21.0/Keras3.15.1 and dependencies. Integrity checks remained enabled throughout. No installer/download process remains running.

`.venv\Scripts\python.exe scripts/train_centralized_fnn.py`: all three CPU runs completed, 20 epochs each. Selected validation-loss epochs cardio19/full14/reduced19. Test accuracy/recall/F1/AUC: cardiovascular .733732/.680265/.716568/.804465; diabetes full .853162/.122525/.203334/.807979; reduced .849305/.036187/.068427/.791198. Exact separate validation/test metrics, history, configuration and hashes in `results/revised_v1/fnn/{task}/result.json`; local ignored model.keras checkpoints saved. Diabetes recall/F1 are below revised LR at threshold0.5; no test-based tuning performed. No claim of universal improvement, FL, privacy or clinical validity.

Independent artifact checks passed: history length20, selected epoch equals validation argmin, current code/checkpoint SHA-256 matches metadata, test confusion matrices sum to held-out counts. Repeat command refused existing cardiovascular experiment without training. Syntax compilation and diff whitespace checks pass. Legacy data/results and .vscode preserved. Next: Flower three-client smoke run, actual round persistence/dashboard integration, matched local-only comparison. Dashboard remains connected to LR baseline artifacts.

## 2026-11-11 — Week 1 revised partition/baseline/dashboard completion

Read existing partition/dashboard/baseline/test code, status, requirements, ignore rules and Git state. Extended scripts/partition_data.py with --revised mode; legacy mode/outputs preserved. Revised mode verifies saved files then generates three training-only manifests with existing seed42/alpha0.5 algorithm. Counts: cardio A/B/C 10881/11908/21126; diabetes 16101/106296/24467. Cardio minorities A=22 positives, B=669 positives, C=87 negatives; preserved draw and documented severe skew.

Added scripts/revised_baselines.py: fixed Logistic Regression on revised train only, threshold0.5/max_iter2000/seed42, no tuning/refit; saves validation/test metrics, complete parameters, iterations, versions and hashes. Dashboard now loads real revised artifacts, warns on extreme imbalance and validates JSON object type. FL/local/privacy/communication still unavailable. Added tests/test_dashboard.py, extended manifest tests to both generations, and added scripts/smoke_dashboard.py. Updated README/demo/protocol/architecture/status/log and requirements-lock.txt.

Commands/results:

- `python scripts/partition_data.py --revised`: passed after revised-file verification; exhaustive/disjoint training assignments, shared diabetes indices/column alignment, no validation/test assigned. Artifact results/revised_partition_summary.json; ignored manifests under data/federated/revised_v1/.
- `.venv\Scripts\python.exe -m pip install -r requirements.txt streamlit`: slow initial download interrupted/retried through approved unsandboxed command; **completed successfully**. No installation process left running. Earlier blocker resolved.
- `.venv\Scripts\python.exe -m pip check`: **No broken requirements found**. pip freeze saved in requirements-lock.txt; Python3.12.4/numpy2.5.4/pandas3.1.1/sklearn1.9.1/scipy1.18.1/Streamlit1.67.0.
- `.venv\Scripts\python.exe scripts/revised_baselines.py`: **three completed runs**, no convergence failure. Test accuracy/recall/F1/AUC: cardio .729942/.660677/.707683/.796270; full diabetes .851745/.156860/.244504/.804241; reduced .849915/.115259/.190219/.785364. Exact validation/test metrics and confusion matrices under results/revised_v1/. Low recall explicitly reported; no claim of improvement against different legacy splits.
- `.venv\Scripts\python.exe -m unittest discover -s tests -v`: initial AppTest attempt resolved relative dashboard path against tests/; corrected harness to absolute path. Final: **7 passed, zero skipped**. Streamlit bare-mode ScriptRunContext warnings only; no app exceptions. Checks actual baseline accuracy/hospital counts, disease/full/reduced selection, A/B/C diabetes hospitals, absent/unreadable/malformed summary handling, deterministic grouping, train-only scaler and both manifest generations' hashes/counts/coverage.
- `.venv\Scripts\python.exe scripts/smoke_dashboard.py`: **passed**, HTTP200/body ok; results/dashboard_smoke.json. Temporary server terminated in finally block. AppTest separately executes rendered app behavior.
- Compilation and git diff --check pass. Existing baseline code/results/data preserved; raw/new records and row manifests remain ignored. No unrelated refactor or Git commit.

Week 1 exit criteria met for the prototype, with provenance/label-semantics limitations recorded. Next: FNN, three-client Flower/FedAvg smoke run, real rounds/status/participation persistence, local-only/centralized FNN comparisons, communication bytes and rehearsal. No FL or privacy result claimed.

## 2026-11-11 — Separate revised splits and training-only scaling

User requested next step. Read current protocol, source/ignore rules and Git state; preserved existing changes. .venv dependency probe still fails (`No module named pandas`). Implemented standard-library scripts/prepare_revised_data.py and scripts/verify_revised_data.py, with tests/test_revised_data.py. Documented 64/16/20 ratio, seeded class-balanced group assignment, unchanged cleaning rules and centralized simulation scaling limitation. Added ignore rule for generated revised_v* data. No notebook, legacy dataset, existing baseline script/result, hospital manifest or dashboard was overwritten.

Commands/results:

- `python -m unittest discover -s tests -v`: **4 passed**, including deterministic conflicting-label feature grouping and scaler invariance to held-out values/constant feature handling.
- `python scripts/prepare_revised_data.py`: passed on audited raw hashes. Cardio retained 68616 -> train 43915, validation 10978, test 13723. Diabetes retained 229474 -> 146864/36716/45894, shared full/reduced assignments. Saved separate CSVs, training scaler JSON and source-row indices; aggregate hashes/configuration in results/revised_data_summary.json.
- `python scripts/verify_revised_data.py`: passed independently on saved files; zero pairwise feature overlap across all representations; unique source IDs, class counts, finite values, hashes, train mean/variance and diabetes alignment checked. Evidence results/revised_data_verification.json.
- `python -m py_compile scripts/prepare_revised_data.py scripts/verify_revised_data.py tests/test_revised_data.py`: passed.
- Re-run protection: subprocess returned expected code 2 / Output already exists; summary hash unchanged.
- All six legacy CSV hashes compared to prior audit: unchanged. git check-ignore confirmed revised CSV/scaler exclusion; git diff --check passed (line ending notices only).

Updated README, project-status.md, architecture.md, experiment-protocol.md, weekly-log.md and .gitignore; added two scripts, tests, two aggregate result JSONs. Raw/processed records and source-row manifests remain local/ignored. No new model metrics claimed. Next: generate separately versioned revised hospital partitions, install required ML packages, train matched revised baselines, and connect revised outputs before FNN/Flower work. Existing dashboard/hospital data remains legacy/provisional; exact Kaggle versions and positive-label dictionary semantics remain unverified.

## 2026-11-11 — Raw dataset intake

Inspected Git status, master plan and prior protocol/log before changes. User supplied `data/raw/cardiovascular/cardio_train.csv` and `data/raw/diabetes/diabetes_binary_5050split_health_indicators_BRFSS2015.csv`. Standard-library CSV/hash audit verified cardiovascular 70000 x 13, target counts 35021/34979, 24 duplicates ignoring id; diabetes 70692 x 22, target counts 35346/35346, 1635 exact duplicates. Both have zero empty cells. Added aggregate `results/raw_data_audit.json` and `docs/dataset-sources.md`; updated status/protocol. `git check-ignore` confirms both received files are excluded. Existing raw/processed files and experiment outputs preserved.

Blocker: supplied diabetes is the balanced 5050split variant; current experiments select `diabetes_binary_health_indicators_BRFSS2015.csv` (253680 source rows). Do not rename or substitute it. Requested correct variant before combined revised-data generation. Original Kaggle versions and download dates are unverified; received hashes recorded. No revised splits or new model results claimed.

## 2026-11-11 — Week 1 audit

Read master plan, README, all Python source, notebook code/saved output, processed schemas, baseline JSON, HTML demo, requirements, ignore rules, Git status/history and directory scaffolding. Initial tracked tree clean; preserved untracked .vscode and master plan. Proposal DOCX exists; full narrative/citations not yet audited.

Created project-status.md, architecture.md and experiment-protocol.md. Added standard-library `scripts/audit_data.py` and ran `python scripts/audit_data.py` successfully over all six CSVs; generated `results/data_audit.json`. Found no missing/nonfinite values, but cross-split complete-row collisions: cardio 204, diabetes full 3, reduced 7017. Existing notebooks, CSVs, scripts and baseline results preserved.

Dependency probe: system pandas import failed because numpy/dateutil missing; sklearn/Flower/FNN frameworks/Streamlit absent. Created ignored local .venv. First `pip install -r requirements.txt streamlit` failed with WinError 10013 network restrictions; retried through required approval flow. Installation outcome and subsequent tests below.

Audit complete before hospital/dashboard implementation. Highest safe tasks: reproducible provisional training-only manifests, aggregate client tables, real saved-results dashboard; preserve legacy splits and mark integrity limitations. Critical decisions remain exact deadline, collision/validation protocol, primary diabetes representation and privacy scope.

### Confirmed decisions and Week 1 implementation

Team confirmed Evaluation 1 is 1 December 2026 (20 days away), supervisor approved current dataset switch, and approved separate revised grouped splits from pinned raw data with validation while preserving legacy files. Recorded these in status/protocol; raw files/version remain unavailable. Revised data generation has not been run. Proposal text extracted with Python zipfile/XML; found obsolete Pima/Cleveland, min-max preprocessing, March deadline and unimplemented privacy/encryption claims. Citation/legal accuracy was not externally reviewed. Existing DOCX preserved.

Added `scripts/partition_data.py`, `dashboard.py`, `tests/test_week1.py`, `results/partition_summary.json`, `docs/evaluation-1-demo.md`; updated `.gitignore`, `requirements.txt`, `README.md`, architecture/protocol/status/log. README diabetes dataset corrected and launch commands added. Streamlit is the only new direct dependency; no backend service/database was added. Manifests are ignored, contain only indices and can be regenerated. Diabetes representations share indices after exact shared-column alignment verification.

Commands and outcomes:

- `python scripts/partition_data.py`: passed, alpha=0.5/seed=42; three nonempty hospitals per disease, exhaustive disjoint training-index assignment. Cardio A/B/C 20593/9619/24680; diabetes 31755/118314/33510. Saved aggregate class counts and source hashes.
- `python -m unittest discover -s tests -v`: 2 passed, checking reproducibility/coverage and real manifests against source hashes/label counts.
- `python -m py_compile scripts/audit_data.py scripts/partition_data.py dashboard.py tests/test_week1.py`: passed.
- `git diff --check`: passed (Git reports LF-to-CRLF normalization notices).
- `git check-ignore data/federated/cardiovascular/hospital_A_indices.json`: confirmed ignored.
- Python 3.8 dependency fallback also lacks numpy. Do not claim baseline reruns or dashboard launch based on compilation alone.
- Approved dependency installation reached package resolution but was interrupted during the 11.2 MB Streamlit wheel download because progress remained slow; no successful install is claimed. `.venv\Scripts\python.exe -m streamlit run dashboard.py --server.headless true` fails with `No module named streamlit`. Dashboard launch/runtime acceptance remains blocked until `pip install -r requirements.txt` completes. No installation process was intentionally left running. No baseline reruns were needed to repeat historical work during this audit.

Remaining: obtain/pin raw sources, produce approved revised datasets/scalers with validation, regenerate partitions and baselines, implement common FNN/Flower/FedAvg and local baselines, save actual round/communication history, integrate dashboard, align proposal and rehearse. Proposed dates in evaluation-1-demo.md; team ownership must be reconfirmed.

## 2026-11-11 — Correct diabetes replacement verified

Verified selected raw diabetes CSV: 253680 x 22, Diabetes_binary 0=218334/1=35346, 24206 duplicates; zero empty/nonfinite numeric cells. Cardiovascular remains 70000 x 13 with 24 duplicates ignoring id. Ran standard-library CSV schema/count/finite-value/hash checks and asserted expected diabetes dimensions; passed. Updated results/raw_data_audit.json, docs/dataset-sources.md, project-status.md and experiment-protocol.md. git check-ignore confirmed both files excluded. Raw availability blocker resolved; Kaggle versions remain unknown. No processed datasets, baseline results or code changed. Next: implement approved separate grouped train/validation/test preparation with saved training-only scalers, then regenerate partitions and comparable baselines.
# 19 November 2026 — notebook workflow

Added centralized FNN and sequential three-hospital Flower FedAvg notebooks with
Colab data-transfer instructions. Cardiovascular two-round/one-local-epoch smoke
saved model, round participation and validation metrics under
`results/revised_v1/notebook_fedavg_smoke/20261119T134346065427Z/cardiovascular/`.
Test untouched. Flower 1.28.0 installed; nine tests pass and pip check clean.
Colab runtime and networked orchestration remain unverified/unimplemented.
The initial headless run reached artifact saving then blocked on plot display;
the checker now selects Agg. A fresh full notebook run exited successfully at
`results/revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/cardiovascular/`
and reproduced both round metrics. Notebook cells remain output-free.
