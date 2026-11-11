# Federated Learning for Cross-Hospital Disease Prediction

> A research-based Final Year Project exploring privacy-preserving disease prediction using Federated Learning across distributed healthcare environments.

## 📌 Overview

Healthcare institutions generate large amounts of sensitive patient data that can be valuable for developing machine learning models. However, directly sharing patient data between hospitals raises significant privacy and security concerns.

This project investigates the use of **Federated Learning (FL)** to train disease prediction models across distributed healthcare clients without requiring their raw patient data to be centralized.

The project focuses on two major healthcare prediction tasks:

* 🫀 **Cardiovascular Disease Prediction**
* 🩺 **Diabetes Prediction**

The ultimate goal is to investigate whether federated models can achieve competitive predictive performance while keeping sensitive healthcare data distributed.

---

## 🎯 Research Problem

Traditional machine learning approaches typically require data from different healthcare institutions to be collected into a central location.

For healthcare data, this can introduce:

* Privacy concerns
* Data-sharing limitations
* Security risks
* Institutional data ownership issues
* Difficulty in combining data from different healthcare environments

This project explores **Federated Learning** as an alternative approach where participating clients can collaboratively train a global model while keeping their local data decentralized.

---

## 🔬 Research Objectives

The main objectives of this project are to:

1. Investigate Federated Learning for healthcare disease prediction.
2. Develop predictive models for cardiovascular disease and diabetes.
3. Preprocess and prepare healthcare datasets for machine learning.
4. Simulate distributed healthcare clients.
5. Investigate the impact of non-IID data distributions on federated learning.
6. Compare centralized and federated learning performance.
7. Investigate privacy-preserving techniques for federated healthcare learning.
8. Evaluate model performance using appropriate classification metrics.
9. Develop an interface for interacting with the final prediction system.

---

## 📊 Datasets

### 1. Cardiovascular Disease Dataset

The cardiovascular disease dataset contains **70,000 patient records** and multiple demographic, clinical, and lifestyle-related features.

**Source:** Kaggle

[Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset/data)

The dataset is used to investigate binary cardiovascular disease prediction.

### 2. Diabetes Health Indicators Dataset

The current notebook uses Kaggle lexteboul/diabetes-health-indicators-dataset, file diabetes_binary_health_indicators_BRFSS2015.csv (253,680 source rows in saved notebook output). Full and reduced feature sets are representations of this same dataset. The supervisor-approved dataset switch was confirmed by the team on 11 November 2026.


---

## 🧹 Current Progress

### Phase 1 — Data Preprocessing ✅

The initial data preprocessing stage has been completed.

Current work includes:

* Dataset loading and inspection
* Dataset structure analysis
* Data type identification
* Missing-value analysis
* Duplicate analysis
* Feature inspection
* Data cleaning
* Categorical feature handling
* Numerical feature preparation
* Target variable preparation
* Preparation of datasets for subsequent machine learning experiments

> Centralized baselines are now available for cardiovascular data and both diabetes feature representations. The diabetes `full` and `reduced` files are two representations of the same dataset.

---

## 🧠 Planned Methodology

The project will progressively investigate the following pipeline:

```text
Raw Healthcare Data
        │
        ▼
Data Preprocessing
        │
        ▼
Feature Preparation
        │
        ▼
Centralized Baseline Models
        │
        ▼
Client / Hospital Simulation
        │
        ▼
Non-IID Data Distribution
        │
        ▼
Federated Learning
        │
        ▼
Global Model Aggregation
        │
        ▼
Performance Evaluation
        │
        ▼
Privacy & Security Experiments
        │
        ▼
Prediction Interface
```

---

`carefl_prototype.html` is a demonstration prototype, not the implemented machine-learning or federated-learning system.

## 🏥 Federated Learning Concept

The intended architecture simulates multiple healthcare institutions as independent clients.

```text
                  ┌─────────────────────┐
                  │   Central Server    │
                  │     FedAvg          │
                  └──────────┬──────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
         Hospital 1     Hospital 2     Hospital 3
          Client 1       Client 2       Client 3
              │              │              │
         Local Data     Local Data     Local Data
              │              │              │
         Local Model    Local Model    Local Model
              └──────────────┼──────────────┘
                             │
                             ▼
                       Global Model
```

The federated system will allow participating clients to train locally and contribute model updates to a global model without directly exchanging their raw training data.

---

## 🤖 Machine Learning

The project will investigate machine learning approaches suitable for binary disease prediction.

Planned experiments include:

* Logistic Regression
* Feedforward Neural Networks
* Centralized learning
* Federated learning
* Multiple simulated clients
* IID and non-IID data distributions

---

## 🔐 Privacy & Security

Because healthcare data is highly sensitive, privacy is an important component of this research.

Planned investigations include:

* Federated Learning privacy limitations
* Gradient leakage
* Membership inference attacks
* Differential privacy
* Privacy–utility trade-offs

These experiments will help evaluate whether federated learning alone is sufficient for protecting sensitive healthcare information.

---

## 📈 Evaluation

Model performance will be evaluated using appropriate classification metrics, including:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix

Federated models will also be compared with centralized baseline models to investigate the performance impact of decentralized training.

---

## 🛠️ Technology Stack

### Programming

* Python

### Machine Learning

* Scikit-learn
* TensorFlow / Keras

### Federated Learning

* Flower

### Data Processing

* Pandas
* NumPy

### Visualization

* Matplotlib
* Seaborn

### Planned Application

* Streamlit / Flask / FastAPI

---

## Project Structure

The repository is organized around the current preprocessing and centralized baseline work. Non-IID partitions and federated training remain future work.

```text
README.md
requirements.txt
.gitignore
data/
  processed/
    cardiovascular/  # train.csv, test.csv
    diabetes/        # full/reduced train and test representations
  federated/         # reserved empty hospital partition folders
notebooks/
  cardiovascular/01_preprocessing.ipynb
  diabetes/01_preprocessing.ipynb
scripts/
  cardio_baseline.py
  diabetes_baseline.py
results/
  cardiovascular/centralized_baseline.json
  diabetes/
    centralized_baseline_full.json
    centralized_baseline_reduced.json
docs/FYP_Proposal_Federated_Learning (4).docx
carefl_prototype.html
federated/            # reserved for future implementation
```

---

## 🚧 Project Status

**Current Stage: Preprocessing and centralized baselines**

The project is currently in the initial research and data preparation phase.

Future stages will include:

* [ ] Exploratory Data Analysis
* [x] Centralized baseline models
* [ ] Client/hospital simulation
* [ ] Non-IID data partitioning
* [ ] Federated Learning implementation
* [ ] Model aggregation
* [ ] Centralized vs Federated comparison
* [ ] Privacy experiments
* [ ] Security evaluation
* [ ] Final prediction interface
* [ ] Experimental analysis and documentation

---

Run the centralized baselines from the repository root with `python scripts/cardio_baseline.py` and `python scripts/diabetes_baseline.py`. The diabetes script evaluates both feature representations and writes separate JSON results under `results/diabetes/`.

## 📚 Research Direction

This project follows a research-and-development approach, with emphasis on understanding the practical challenges of applying Federated Learning to distributed healthcare data.

Particular attention will be given to:

**Data heterogeneity → Non-IID distributions → Federated optimization → Model performance → Privacy → Security**

---

## 👩‍💻 Project

**Final Year Project (FYP)**
**Federated Learning for Cross-Hospital Disease Prediction**

Developed as a research-based undergraduate project in Computer Science.

---

## 📜 License

This project is developed for academic and research purposes.

## Verified audit and Week 1 tools (11 November 2026)

Separate revised preparation is now available (legacy files remain unchanged):

```powershell
python scripts/prepare_revised_data.py
python scripts/verify_revised_data.py
```

Preparation requires both selected raw files and their audited hashes; it refuses an existing output directory. Generated records, source indices and training-only scaler JSON are local under ignored `data/processed/revised_v1/`. Target ratios are 64/16/20 with feature-group separation; details and verified counts are in [experiment protocol](docs/experiment-protocol.md). The dashboard now uses separately versioned revised hospital summaries and revised baseline outputs. Do not compare old/new scores as if they used identical splits.

Evaluation 1: **1 December 2026** (team confirmed). See [project status](docs/project-status.md), [protocol](docs/experiment-protocol.md), [architecture](docs/architecture.md), and [weekly log](docs/weekly-log.md). These qualify older progress claims above: processed train/test content overlap remains unresolved, and Flower/FNN training is not implemented.

From the repository root (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
python scripts/audit_data.py
python scripts/partition_data.py --revised
.\.venv\Scripts\python.exe scripts/revised_baselines.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/smoke_dashboard.py
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

The dashboard reads `results/revised_partition_summary.json` and `results/revised_v1/` baseline JSON; absent outputs appear unavailable. Local/federated/privacy results remain unavailable. Hospital manifests contain only revised training row indices, are ignored by Git, and are regenerated with seed 42, alpha 0.5. No raw records are displayed. Existing HTML remains a separate labelled synthetic demo. Legacy partition/baseline commands and outputs are retained separately.

Week 1 runtime verification completed: three revised baselines, seven passing tests and local server HTTP200 health check. For tested Windows/Python3.12 versions use `pip install -r requirements-lock.txt` inside the environment. This is a version snapshot, not a cross-platform guarantee. Flower/FNN training remains Week 2 work.
