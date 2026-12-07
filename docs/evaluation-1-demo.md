# Evaluation 1 rehearsal — 1 December 2026

The demo shows verified hospital partitions and a held-out comparison of
centralized, hospital-local, and FedAvg neural networks for cardiovascular
disease and both diabetes feature sets. The earlier two-round cardiovascular
smoke run is also available as a short walkthrough.

From repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/smoke_dashboard.py
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Select cardiovascular and walk through the training counts and class distributions for Hospitals A, B, and C. Open **Central server** and show all three hospitals participating in both rounds. Validation loss falls from 0.727 to 0.699 and ROC-AUC rises from 0.535 to 0.708. In the comparison table, Hospitals A and B predict every validation row as negative at threshold 0.5, while Hospital C predicts every row as positive. Discuss recall alongside F1 and ROC-AUC.

Each local model trains for two epochs and retains Adam state. The FedAvg clients train for one epoch per round and reset Adam each round. The comparison uses a shared validation split. The centralized Logistic Regression table reports held-out test metrics. Switch to diabetes and compare the full and reduced held-out results. Explain that each diabetes threshold was chosen to maximize F1 on validation. Expand FedAvg rounds and participation to show the three clients and measured array sizes. Open **Networked FedAvg and measured traffic** to show the three-seed validation results and measured bytes from the separate localhost network experiment. The research report records the TLS check and its limits.

Suggested narration: “These three simulated hospitals have different class balances. Hospital A has 22 positive examples and Hospital C has 87 negatives. All three contribute to each round of the shared model. Hospital C's local model has perfect recall because it calls every validation case positive. The FedAvg model has higher F1 and lower loss in this preliminary run. We used one seed, a shared validation split, and different optimizer-state handling for the local and federated runs.”

## Longer cardiovascular follow-up

Use 10 rounds with all three clients, one local epoch per round, batch size 256, and seed 42. Select the checkpoint with the lowest validation binary cross-entropy, using the earlier round for ties. The runner reads only training and validation data.

```powershell
.\.venv\Scripts\python.exe -m scripts.train_cardiovascular_fedavg --rounds 10 --output results/revised_v1/fedavg/cardiovascular_rerun
```

All three clients participated in all 10 rounds. Round 10 had the lowest validation loss (0.677559) and a validation ROC-AUC of 0.773518. Reloading its checkpoint reproduced the saved metrics. The dashboard walkthrough uses the two-round run because its client training budget matches the local baselines in number of passes over each hospital's data.

Show the revised protocol and zero feature-vector overlap evidence. Content grouping does not establish patient identity or real-hospital generalization. Legacy overlap findings remain relevant to historical results. The UI displays no raw patient rows and loads saved aggregate outputs without running training.

## Compressed work plan (proposed, not completed)

- 12–15 November: retrieve pinned raw sources, implement separately versioned group-safe train/validation/test datasets and train-only fitted scalers; regenerate partitions, validate class balance and baseline comparability.
- 16–21 November: same FNN on three clients, Flower FedAvg smoke run for one disease then both; persist real rounds, client participation and failure status; add local-only baselines.
- 22–26 November: comparable centralized/local/federated results, actual communication byte counts, dashboard integration and limitations.
- 27–30 November: reproducibility checks, documentation/proposal alignment, presentation and full rehearsal; stabilize rather than add advanced scope.
- 1 December: Evaluation 1. Reconfirm team owners and supervisor expectations immediately.

The cardiovascular demo includes saved round history and local-only validation results. Run the dashboard tests and rehearse the walkthrough before Evaluation 1.
