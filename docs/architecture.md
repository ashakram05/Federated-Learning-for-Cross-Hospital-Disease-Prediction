# Architecture

## Measured network federation

The orchestrator materializes three temporary client CSVs using the revised
training manifests. It launches one Flower server and three independently
running clients. The server reads the revised validation CSV. Clients read
their assigned partition and return model weights plus sample count,
hospital identifier, and training loss. Sample-weighted FedAvg aggregates the
three updates and the server evaluates the new global model.

Each client's gRPC connection goes through a dedicated localhost TCP relay.
The relay totals bytes in each direction and persists only byte counts.
The measured stream contains application data and protocol framing above TCP.
The optional TLS mode passes encrypted bytes through the same relay. Workers,
temporary client files, and the optional ephemeral certificate are cleaned up
when the run ends.

## Matched held-out comparison, 30 November 2026

`scripts/compare_fnn.py` reuses the shared model, verified training partition
summary, and sequential Flower FedAvg runner for each task. It saves
validation selections before evaluating the same test split across models.
The Streamlit server tab reads the resulting aggregate metrics and round
history for the selected task. Checkpoints and row-level data stay local.


## Shared FNN and centralized runner — 16 November 2026

Verified revised CSVs -> `scripts/train_centralized_fnn.py` -> `federated/model.py` common Keras factory -> validation-loss checkpoint selection -> separate validation/test metrics. Aggregate results and learning curves are saved under `results/revised_v1/fnn/{task}/result.json`; local ignored `model.keras` checkpoints support reload and later weight exchange. The common factory accepts feature width, so each disease/representation has separate weights with the same hidden architecture. No Flower server/client or local-only training is added by this step. Dashboard continues to show the existing Logistic Regression baseline.

## Current revised integration — 11 November 2026

`scripts/partition_data.py --revised` verifies revised files, then writes revised-training row manifests under `data/federated/revised_v1/` and `results/revised_partition_summary.json`. Original partition mode/artifacts remain available separately.

`scripts/revised_baselines.py` verifies revised files, fits fixed Logistic Regression models on training only, and saves validation/test metrics plus configuration, versions and hashes under `results/revised_v1/{disease}/centralized_baseline*.json`. Baseline execution status is in weekly-log.md.

`dashboard.py` now reads revised summary and revised baseline paths. Streamlit provides hospital selection/counts/classes and central baseline metrics; unavailable FL/local/privacy/communication outputs are explicitly labelled. It requires no training service or database. `tests/test_dashboard.py` exercises actual Streamlit render/selection/error handling when dependencies are installed. Earlier architecture notes describing a legacy-only dashboard are superseded.

## Revised preparation added 11 November 2026

Audited raw CSV bytes -> `scripts/prepare_revised_data.py` -> ignored `data/processed/revised_v1/{cardiovascular,diabetes}/` (group-disjoint train/validation/test CSVs, JSON training scaler and raw source-row manifests) -> aggregate `results/revised_data_summary.json`.

`scripts/verify_revised_data.py` independently reads saved files and verifies overlap, indices, hashes, scaling and full/reduced alignment -> `results/revised_data_verification.json`. This standard-library pipeline does not require ML packages. Existing baseline scripts, hospital manifests and dashboard remain connected to legacy paths; they have not silently switched to revised data. Next integration must explicitly version the revised experiments and regenerate hospital partitions from revised training only.

## Implemented at audit (2026-11-11)

`notebooks/{cardiovascular,diabetes}/01_preprocessing.ipynb` -> tracked `data/processed/` CSV train/test splits -> `scripts/{cardio,diabetes}_baseline.py` -> `results/{cardiovascular,diabetes}/centralized_baseline*.json`.

`scripts/audit_data.py` reads all six processed files and writes aggregate schema, hashes, counts and content-overlap diagnostics to `results/data_audit.json`; it does not write patient records.

`carefl_prototype.html` is independent synthetic UI, not a training backend. `federated/` and `data/federated/` were empty scaffolding. No server, client, model persistence, API or database exists. Proposal is documentation, not implementation evidence.

## Implemented Week 1 extension

`scripts/partition_data.py` reads training CSVs -> ignored `data/federated/{disease}/hospital_{A,B,C}_indices.json` and tracked `results/partition_summary.json` -> `dashboard.py` reads summaries and centralized JSON. No copied patient CSVs, API or database. Partitions are provisional until overlap/validation protocol is resolved. Dashboard handles absent/invalid JSON and shows FL/local/privacy as not implemented or not run. Launch: `.venv\Scripts\python.exe -m streamlit run dashboard.py`.

Subsequent implementation: each simulated hospital loads only its own training indices -> common FNN architecture -> Flower client exchanges parameters -> coordinating FedAvg server -> real round/participation/metric history -> dashboard. Test remains outside client training; validation and preprocessing protocol must be finalized first. This future path is not implemented by the existing HTML demo.
