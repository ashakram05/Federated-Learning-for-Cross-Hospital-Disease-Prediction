# Federated Learning for Cross-Hospital Disease Prediction

This final-year research project compares centralized, hospital-local, and
federated models for disease prediction using public datasets. Three simulated
hospitals receive non-IID training partitions, letting the project study how
differences in class prevalence affect federated training.

## Current results

The revised protocol uses group-aware train, validation, and test splits and
fits scaling on training data only. Independent verification found zero shared
feature vectors across splits for all three task representations. The
[experiment protocol](docs/experiment-protocol.md) describes the split and
evaluation rules, and the [verification report](results/revised_data_verification.json)
records the saved checks.

Centralized logistic regression and feedforward neural network (FNN) results
are available for cardiovascular disease and both diabetes feature sets. The
diabetes feature sets use the same records and split assignments.

| Centralized FNN task | Test ROC-AUC | Test recall |
| --- | ---: | ---: |
| [Cardiovascular](results/revised_v1/fnn/cardiovascular/result.json) | 0.804 | 0.680 |
| [Diabetes, full features](results/revised_v1/fnn/diabetes_full/result.json) | 0.808 | 0.123 |
| [Diabetes, reduced features](results/revised_v1/fnn/diabetes_reduced/result.json) | 0.791 | 0.036 |

The matched comparison trains centralized, hospital-local, and Flower FedAvg
neural networks for all three task representations. Models share the same
architecture, train/validation/test splits, and maximum of ten passes over
each training row. The run freezes checkpoints and diabetes thresholds on
validation data before evaluating the shared held-out test split. The
dashboard shows test metrics and FedAvg round history. See the
[comparison protocol](docs/experiment-protocol.md#matched-fnn-comparison-30-november-2026).

The held-out comparison uses one training seed. The separate networked study
measures localhost traffic across three training seeds and includes a TLS
privacy check. See the [research report](docs/research-report.md).

## Run locally

From the repository root in PowerShell, create a Python 3.12 environment. Use
the lock file for the versions tested on Windows.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-lock.txt
& $python -m streamlit run dashboard.py
```

The read-only dashboard uses committed experiment results and can launch from
a fresh clone.

### CareFL web frontend

The Evaluation 1 web frontend lives in [frontend/](frontend/README.md). It reads
the same saved results and needs only Node.js:

```powershell
cd frontend
npm install
npm run dev
```

The Streamlit dashboard remains the fallback. The [demo guide](docs/evaluation-1-demo.md) describes the
dashboard and the separate HTML prototype.

### Reproduce training

Place the selected raw CSVs at the paths below. Raw inputs, generated revised
splits, hospital manifests, and model checkpoints are local Git-ignored files.
The [dataset notes](docs/dataset-sources.md) and
[raw-data audit](results/raw_data_audit.json) record the expected inputs and hashes.

| Dataset | Raw file |
| --- | --- |
| [Cardiovascular Disease](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) | `data/raw/cardiovascular/cardio_train.csv` |
| [Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) | `data/raw/diabetes/diabetes_binary_health_indicators_BRFSS2015.csv` |

Generate revised splits and training-only hospital manifests, then write
FNN outputs to fresh paths. The logistic regression command refreshes the saved baseline JSON files.

```powershell
& $python scripts/prepare_revised_data.py
& $python scripts/verify_revised_data.py
& $python scripts/partition_data.py --revised
& $python scripts/revised_baselines.py
& $python scripts/train_centralized_fnn.py --output results/revised_v1/fnn_rerun
& $python scripts/train_local_fnn.py --output results/revised_v1/local_fnn_rerun/cardiovascular/result.json
& $python -m scripts.compare_fnn --output results/revised_v1/matched_fnn_rerun
```

For Jupyter or Colab, start with the
[centralized FNN notebook](notebooks/02_centralized_fnn.ipynb) and continue with
the [two-round FedAvg smoke notebook](notebooks/03_federated_fnn_smoke.ipynb).
Both use [the shared model](federated/model.py). See the
[notebook setup guide](notebooks/README.md) for supplying data.

```powershell
& $python -m unittest discover -s tests -v
& $python scripts/check_training_notebooks.py
```

## Repository guide

| Path | Contents |
| --- | --- |
| `federated/` | Shared Keras model and training utilities |
| `scripts/` | Data audits, preparation, partitioning, training, and dashboard checks |
| `notebooks/` | Preprocessing and interactive training workflows |
| `results/revised_v1/` | Revised baseline, FNN, and FedAvg experiment outputs |
| `results/data_audit.json` | Audit of legacy processed data, kept with the historical results |
| `docs/` | [Architecture](docs/architecture.md), [project status](docs/project-status.md), and [weekly log](docs/weekly-log.md) |
