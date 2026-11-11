# Evaluation 1 rehearsal — 1 December 2026

The Week 1 demo now launches with real revised partitions and three saved baseline runs. This is not yet an end-to-end federated demonstration.

From repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
python scripts/audit_data.py
python scripts/verify_revised_data.py
python scripts/partition_data.py --revised
.\.venv\Scripts\python.exe scripts/revised_baselines.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/smoke_dashboard.py
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Select each disease and Hospital A/B/C. Show actual revised training counts and class distributions. Cardiovascular clients have extreme label skew; do not hide this. Switch diabetes representations to inspect revised centralized metrics if available. Explain recall alongside accuracy. Show the central server view: FL/local metrics and communication remain unavailable, privacy not implemented. Explain that the existing synthetic HTML is a separate design prototype.

Show the revised protocol and zero feature-vector overlap evidence. Content grouping does not establish patient identity or real-hospital generalization. Legacy overlap findings remain relevant to historical results. The UI displays no raw patient rows and loads saved aggregate outputs without running training.

## Compressed work plan (proposed, not completed)

- 12–15 November: retrieve pinned raw sources, implement separately versioned group-safe train/validation/test datasets and train-only fitted scalers; regenerate partitions, validate class balance and baseline comparability.
- 16–21 November: same FNN on three clients, Flower FedAvg smoke run for one disease then both; persist real rounds, client participation and failure status; add local-only baselines.
- 22–26 November: comparable centralized/local/federated results, actual communication byte counts, dashboard integration and limitations.
- 27–30 November: reproducibility checks, documentation/proposal alignment, presentation and full rehearsal; stabilize rather than add advanced scope.
- 1 December: Evaluation 1. Reconfirm team owners and supervisor expectations immediately.

Minimum remaining gate: reproducible actual FL run plus dashboard round integration. No privacy experiment or scientific success criterion is satisfied merely by launching this Week 1 dashboard.
