# Experiment protocol

## Networked validation and transport measurement

Use the revised v1 partitions and keep their assignments fixed. Run training
seeds 42, 43, and 44 independently for each task. Each run has two Flower
FedAvg rounds, three participating clients, one local epoch per round, and a
batch size of 256. Seed changes affect initialization, dropout, and training
shuffle. Clients reset Adam each round. Report mean and sample standard
deviation of the final-round validation metrics across seeds. This network
experiment uses validation data for scoring. The separate matched experiment
reports held-out test results.

Per-client TCP relays count each forwarded byte once in each direction from
connect to disconnect. Counts include connection setup, gRPC, HTTP/2, and
TLS records when enabled. TCP/IP headers, acknowledgments, retransmissions,
and timing on real hospital links are outside the measurement. The TLS
verification probes connect directly and are outside the per-client counts.

## Matched FNN comparison, 30 November 2026

The revised cardiovascular, diabetes full, and diabetes reduced splits use
version 1 Kaggle inputs verified by exact SHA-256 match. The
[dataset-source notes](dataset-sources.md) show the diabetes label crosswalk.
Binary class 1 is the survey-derived diabetes category. Prediabetes maps to 0.

Run `python -m scripts.compare_fnn --output results/revised_v1/matched_fnn_rerun`
from the repository root. For each task, train the shared FNN centrally, at
each of the three hospitals separately, and with sample-weighted Flower
FedAvg. Seed 42, batch size 256, and a maximum of ten passes per training
record are shared across modes. The global run uses ten rounds with one
local epoch and resets Adam per client per round. Centralized and local
models retain optimizer state. Model selection uses the lowest validation
cross-entropy, with the earliest step winning ties.

Cardiovascular uses threshold 0.5. For each diabetes model, evaluate the
default threshold on validation and choose the threshold that maximizes
validation F1, favoring the higher threshold in a tie. Save the checkpoint
hashes and thresholds to selection.json before loading the common held-out
test split. Report test ROC-AUC, average precision, precision, recall, F1,
accuracy, loss, and confusion matrix. Prior centralized experiments used a
longer budget and remain separate. This comparison is single-seed and all
clients run sequentially on one machine. Reported bytes are model-array
uploads before serialization.


## Centralized shared FNN — 16 November 2026

`federated/model.py` defines the common TensorFlow/Keras architecture for future centralized, local-only and Flower clients: input width from the saved feature schema, Dense(64, ReLU), Dropout(0.3), Dense(32, ReLU), Dropout(0.3), Dense(1, sigmoid). Adam learning rate 0.001, binary cross-entropy, seed 42 and deterministic TensorFlow operations. Model weights can be exchanged using Keras get_weights/set_weights; no client/server is implemented here.

`scripts/train_centralized_fnn.py` verifies revised data before fitting. Default experiment: 20 epochs, batch size 256, shuffled training only, no class weights, no extra preprocessing, fixed threshold 0.5. These epoch/batch choices are an initial bounded experiment, not a tuned optimum. Save the checkpoint with lowest validation loss across the 20 epochs; do not refit train+validation. Load and evaluate test only after checkpoint selection. Report accuracy, precision, recall, F1, ROC-AUC, average precision, binary cross-entropy and confusion matrix for validation and test separately. All three representations are run separately; diabetes variants share source assignments.

Outputs under `results/revised_v1/fnn/{cardiovascular,diabetes_full,diabetes_reduced}/`: tracked `result.json` with learning curves, selected epoch, configuration, features, data/code/checkpoint hashes, row counts, versions and runtime; ignored local `model.keras` with optimizer state. Existing experiment folders are refused; use a new `--output` directory for repeat experiments. Seeds/deterministic operations support reproduction on the same software/hardware, not universal bitwise portability. This single-seed centralized experiment does not establish FL, privacy or clinical performance. Future comparisons must explicitly match or report training budgets.

Reference for deterministic execution: https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism

Execution completed 16 November: all three 20-epoch CPU runs; selected epochs cardiovascular19/diabetes-full14/diabetes-reduced19. Exact results under `results/revised_v1/fnn/`; nine tests pass and package check is clean. Diabetes recall/F1 at threshold0.5 are below revised LR; do not tune on these observed test results. These completed FNN runs supersede historical statements below that FNN is not implemented. Flower/local-only/privacy are still pending.

## Revised hospital/baseline integration — 11 November 2026

Executed successfully: all three revised baselines, seven tests and dashboard live health check. Exact validation/test outputs: results/revised_v1/; dependency snapshot: requirements-lock.txt. No convergence failure. Test accuracy/recall: cardio .729942/.660677, diabetes full .851745/.156860, reduced .849915/.115259. Validation has not selected a threshold/configuration. Displayed centralized metrics and a launching dashboard do not constitute an FL experiment.

`python scripts/partition_data.py --revised` runs saved-data verification and partitions revised training only; legacy default/output remains unchanged. Seed 42, alpha 0.5, three clients and allocation algorithm unchanged. `results/revised_partition_summary.json` stores input hashes and exact class counts. Diabetes full/reduced share indices after column-by-column alignment checks. Revised manifests live under ignored `data/federated/revised_v1/`.

| Disease / hospital | Rows | Class 0 | Class 1 |
|---|---:|---:|---:|
| Cardiovascular A | 10881 | 10859 | 22 |
| Cardiovascular B | 11908 | 11239 | 669 |
| Cardiovascular C | 21126 | 87 | 21039 |
| Diabetes A | 16101 | 5491 | 10610 |
| Diabetes B | 106296 | 98739 | 7557 |
| Diabetes C | 24467 | 20172 | 4295 |

Cardiovascular skew is extreme and is a measured limitation, not balanced away or silently resampled. A/B/C are simulated identities, not original hospital identifiers. Training row indices exhaust revised training exactly once; no validation/test indices are added. Identical training feature groups may occur in different clients; group isolation was required across train/validation/test, not between simulated training hospitals.

`scripts/revised_baselines.py` implements separately versioned fixed LogisticRegression(max_iter=2000, random_state=42), threshold 0.5, no class weighting/tuning, training split only. Validation and held-out test metrics saved separately; no train+validation refit. ConvergenceWarning fails the run. Results include complete model parameters, versions, feature order, data/script hashes, iterations and row counts. No model selection uses test metrics. Outputs under `results/revised_v1/` preserve historical JSON. Actual execution/installation evidence and Week 1 completion state are recorded in weekly-log.md.

Dashboard paths now point to revised summary and baseline artifacts; missing results remain unavailable. Local/FNN/Flower/privacy/communication results are still not implemented. Earlier statements that dashboard/manifests use legacy data are superseded by this integration.

## Current revised protocol — implemented 11 November 2026

This section supersedes earlier pending-generation notes below. `scripts/prepare_revised_data.py` generates **separate** `data/processed/revised_v1/` outputs from raw bytes matching `results/raw_data_audit.json` SHA-256 hashes. Kaggle release numbers remain unknown. No legacy split is overwritten; existing output directories are refused.

Split targets: **64% train, 16% validation, 20% test**, seed 42. This preserves a 20% test target and reserves 20% of the remaining pool for validation. The user approved separate grouped revised splits with validation; this ratio is the implementation choice documented here. These are new splits, not subsets of the legacy split, so old and new metrics must not be directly treated as matched experiments.

Cleaning preserves notebook rules: deduplicate before fixed transformations (excluding cardio id); cardio domain filters, age /365.25 rounded to one decimal and gender remapping; diabetes BMI cap 60 and existing feature representations. No missing/nonfinite inputs are accepted; a future missing-value policy would require train-only fitting. Cleaning outcomes match saved notebook counts: cardio 24 duplicates + 1360 outliers removed -> 68616; diabetes 24206 duplicates removed and 805 BMI values capped -> 229474.

Group by **all deterministic transformed predictors, excluding target**; for diabetes group on reduced predictors so full and reduced share assignments and both avoid feature collisions. Conflicting labels sharing features stay together; retain these records rather than infer patient identity. Groups sorted largest first, ties shuffled with seed 42; greedily choose split minimizing the incremental normalized squared error to class-count ratio targets. This is approximately class-stratified group assignment, not sklearn's exact row-stratified splitting. All group sizes are indivisible; resulting counts may differ slightly from target ratios.

| Disease | Train (class 0 / 1) | Validation (class 0 / 1) | Test (class 0 / 1) |
|---|---:|---:|---:|
| Cardiovascular | 43915 (22185 / 21730) | 10978 (5546 / 5432) | 13723 (6933 / 6790) |
| Diabetes, both representations | 146864 (124402 / 22462) | 36716 (31100 / 5616) | 45894 (38875 / 7019) |

Fit scaling **after splitting**, using training records only. JSON stores per-column mean, population variance (ddof=0), scale=sqrt(variance), and scale=1 for constant columns. Apply `(value - mean) / scale` unchanged to validation/test; other columns retain numeric codes. Scaled columns: cardio age/height/weight/ap_hi/ap_lo; diabetes BMI/MentHlth/PhysHlth (PhysHlth absent from reduced). Full/reduced share the same fitted statistics on common columns. Persist `scaler.json` and `source_row_indices.json` per disease (zero-based raw CSV data row, header excluded). Source rows for dropped records are omitted; the remaining rows occur in exactly one split.

Outputs: cardio train/validation/test.csv; diabetes full/reduced train/validation/test.csv. Generated records, scaler and source manifests are ignored by Git. Aggregate `results/revised_data_summary.json` includes source/output/code hashes, Python version, class counts, features, cleaning and group metadata. `results/revised_data_verification.json` records independent saved-file checks: **zero pairwise feature-vector overlap for all three representations**, unique source-index ownership, output hashes, finite cells, aligned diabetes rows, and training scaled means/variances. This does not establish patient-level independence or external hospital generalization. Shared preprocessing is still a centralized simulation step, not a privacy guarantee.

Use validation for selection and thresholds; keep test out of training/model selection. **Hospital partitions and dashboard still use legacy files.** Regenerate separate revised hospital manifests from revised training only before new FL experiments; no validation/test row is to enter client training. New baselines have not yet been trained.

Audited 2026-11-11. Existing experiments and proposed decisions are separated below.

## Existing datasets and preprocessing

Cardiovascular: notebook `notebooks/cardiovascular/01_preprocessing.ipynb` downloads `sulianova/cardiovascular-disease-dataset`, reads `cardio_train.csv`. Initial cell incorrectly uses comma parsing (saved shape 70000 x 1); EDA rereads with `sep=';'` correctly (70000 x 13). Target `cardio`: 0 no disease, 1 disease, as labelled in notebook and baseline. Raw download/version/hash unavailable locally: TODO — VERIFY source provenance, label semantics against original data dictionary and pin version.

Saved outputs: 24 duplicate rows removed ignoring id; 1360 outliers removed, leaving 68616. Bounds: systolic 70–250, diastolic 40–200, systolic >= diastolic, height 100–220, weight 30–200. Age days /365.25 rounded to one decimal; gender 1/2 -> 0/1; id dropped; ordinal cholesterol/gluc preserved. Missing-value median/mode branch runs before split, but saved output reports zero missing, so no imputation was applied. StandardScaler fits training age/height/weight/ap_hi/ap_lo only.

Diabetes: `notebooks/diabetes/01_preprocessing.ipynb` loads `alexteboul/diabetes-health-indicators-dataset`, file `diabetes_binary_health_indicators_BRFSS2015.csv`. Saved raw shape 253680 x 22. Target `Diabetes_binary`, values 0/1; baseline labels 0 no diabetes, 1 diabetes. Whether original positive category includes prediabetes: TODO — VERIFY from source dictionary; code preserves original binary values and performs no remapping. Dataset version/hash not recorded. Zero missing reported; generic missing branch drops rows. Remove 24206 duplicates -> 229474; cap 805 BMI values at 60; cast binary/ordinal columns to integers. Full retains 21 predictors; reduced drops GenHlth, PhysHlth, DiffWalk (18 predictors). Their description as leakage-risk columns is a notebook hypothesis, not proven target leakage. Scale BMI/MentHlth and full PhysHlth using training statistics only.

Both: stratified 80/20 train/test, random_state=42, before hospital partitioning; no validation set. Feature order and data hashes are recorded by `results/data_audit.json`. No persisted scaler/model artifacts. Existing globally prepared processed data imply centralized preprocessing; do not describe this stage as decentralised private preprocessing.

## Legacy models

LogisticRegression(max_iter=2000, random_state=42), default sklearn solver/settings, threshold 0.5, no class weighting. Existing scripts calculate accuracy, precision, recall, F1, ROC-AUC and [0,1] confusion matrix. Keep both disease tasks separate. Existing test results are historical benchmarks, not model-selection data. Saved JSON does not include runtime package versions or data hashes; reproducibility metadata must be improved for new experiments.

## Unresolved protocol gates

Raw intake update (2026-11-11): cardiovascular source file now exists locally; hash/schema/count evidence in `results/raw_data_audit.json`. Diabetes intake is `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` with 70692 balanced records, not the selected 253680-record binary source. It is not used for revised experiments. Correct diabetes variant still required; original Kaggle version/download date and clinical positive-label semantics remain to verify. See `docs/dataset-sources.md`.

Data audit finds cross-split identical processed rows (204 cardio, 3 diabetes full, 7017 reduced); inspect transformation collisions/grouping before declaring final held-out independence. Do not silently rewrite existing splits. Validation fraction, group strategy and training-only fit of all learned preprocessing: TODO — VERIFY / approve. Fit from raw training only for future validation experiments; do not refit on held-out test. Raw datasets must be retrieved with pinned provenance before regeneration.

Implemented provisional hospital simulation: `scripts/partition_data.py`, three clients A/B/C, class-conditional Dirichlet alpha=0.5, fixed seed 42. Python random Gamma draws normalized per class, class indices shuffled, cumulative floor cuts with remainder assigned to C. No resampling or class balancing. Row-index manifests reference only existing training CSVs (zero-based data rows, excluding header), with source hashes and class counts. These are provisional legacy-data partitions until integrity gates resolve. Diabetes full/reduced share aligned indices, verified on every shared column and target. No test records allocated by index; this does not remove existing content overlap. Two tests check deterministic/disjoint/exhaustive coverage and real source hashes/counts.

Team confirmed supervisor approval of dataset switch on 2026-11-11. User approved separate revised splits from pinned raw data with grouped identical transformed features and validation, preserving historical files. Implementation/generation is pending raw data/version; exact validation ratio and group stratification must be explicitly recorded when implemented. For diabetes use grouping that also prevents reduced-representation collisions, without treating the two representations as separate patients. Split before learned scaling, fit train only, persist scaler and split IDs, verify zero group overlap, then regenerate partitions from revised training only. Existing processed values cannot provide a validation-isolated scaler.

Planned FNN and Flower FedAvg: not implemented. Proposal specifies TensorFlow/Keras, 64/32 ReLU layers, dropout 0.3, Adam learning rate 0.001, binary cross-entropy, five local epochs and up to 100 rounds. Treat these as proposal settings requiring reconfirmation for the compressed deadline, not verified runs. Batch size, model selection, version/API and client evaluation policy: TODO — VERIFY before training. Parameter/update bytes may be measured later; no network latency/bandwidth measurements exist. Privacy methods/threat model: TODO — VERIFY; no implemented guarantees. Proposal accuracy/DP/attack success targets are aspirations, not observed results.

## Raw replacement verification — 11 November 2026

Selected diabetes raw file now present: diabetes_binary_health_indicators_BRFSS2015.csv, 253680 x 22, labels 0=218334 and 1=35346, 24206 duplicates. Matches notebook source schema/counts. Cardiovascular 70000 x 13, 24 duplicates excluding id. Neither has empty/nonfinite numeric cells. Current hashes in results/raw_data_audit.json; prior balanced-variant blocker superseded. Kaggle release versions/download dates still unknown. No revised split policy has been executed or legacy files overwritten.
