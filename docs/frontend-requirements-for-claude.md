# Frontend implementation brief for Claude

## Your assignment

Implement the complete clickable **Evaluation 1 frontend prototype** for **Federated Learning for Cross-Hospital Disease Prediction** in this repository. Use **CareFL** as the display name. Show the intended system experience from the portfolio-style project entry through coordinator setup, training monitoring, hospital participation, and results. Connect research views to saved aggregate artifacts. Use local simulated interactions to demonstrate workflows that require a future backend.

Deliver working source code and local run/build instructions. Keep the Streamlit dashboard available as a reference and fallback. For a standalone web frontend, use React, TypeScript, and Vite under `frontend/` as the suggested stack. Use a small, explicit build-time import or staging step for allowlisted aggregate JSON from `results/`. The built app must work without training, Python, a database, credentials, or an API. Document how to refresh staged results if you use staging. Keep source result files and training code intact.

Read `dashboard.py` and `tests/test_dashboard.py` for current behavior. Use the JSON artifacts as the authority for values and schemas, with `docs/project-status.md`, `docs/research-report.md`, `docs/experiment-protocol.md`, `docs/dataset-sources.md`, and `docs/evaluation-1-demo.md` for interpretation. The master plan lists acceptance criteria and contains historical milestones. `carefl_prototype.html` is a visual reference with synthetic metrics, different datasets, and simulated controls. Build the deliverable around the current research artifacts.

## Project and shared controls

- Show **Academic research prototype · Simulated hospitals · Public datasets**. Explain that the research has no clinical validation. All records originate from public benchmark datasets distributed into simulated clients, with three hospitals named A, B, and C.
- Keep one task selector in scope across all views. Use cardiovascular disease (`cardiovascular`), diabetes full (`diabetes_full`, 21 features), and diabetes reduced (`diabetes_reduced`, 18 features). A disease selector plus a diabetes-only representation selector is also acceptable. Both diabetes versions use the same client allocation and split membership. Reduced drops `GenHlth`, `PhysHlth`, and `DiffWalk`.
- Dataset labels should identify the Sulianova Cardiovascular Disease Dataset and the BRFSS 2015 Diabetes Health Indicators dataset (Alex Teboul), both verified release v1. Preserve binary label semantics. For diabetes, class 1 is the bundled diabetes category and class 0 includes prediabetes and the no-diabetes/pregnancy-only category.
- Identify the revised v1 group-disjoint train/validation/test setup, train-fitted shared preprocessing, and simulated non-IID allocation. Use task, split, model, threshold, and run labels wherever they affect interpretation.
- Provide the six destinations below and make each reachable through meaningful navigation. Use a shared sidebar within the app and a Coordinator / Hospital workspace switch. Default to cardiovascular and Hospital A. Keep selections synchronized and avoid showing stale data during task or run changes.
- Label artifact-backed views **Saved experiment** and fictional workflow states **Prototype preview** beside the relevant content. Workspace switching is a demo navigation control. Setup and monitoring previews use local UI state and do not require accounts, permissions, training services, or a network connection.

## Six screens and interactions

### 1. Project Overview

- Create a portfolio-style entry page with the project goal, a short academic prototype label, and a diagram showing Hospitals A, B, and C sending model updates to a central Flower FedAvg server.
- Provide **Open Coordinator Console** and **Open Hospital Workspace** actions. Give evaluators a direct route to the saved cardiovascular results.

### 2. Coordinator Console

- Show the current task, a summary of Hospitals A/B/C, and recent saved experiments with links to their results. Show saved participation only where recorded.
- Provide **New Experiment** to open setup and **Replay Saved Run** to open the monitor with the selected artifact-backed run. Any example readiness indicator belongs to the prototype preview.

### 3. Experiment Setup

- Provide a form for the task, participating hospitals, round count, and local epochs. Default to all three simulated hospitals and allow the evaluator to review and edit the choices. Validate positive whole-number budgets and require at least two hospitals for the preview.
- Include a review step summarizing the configuration and a **Preview Training** action that passes those choices into the monitor's simulated mode. Keep the form values when returning to edit. The preview must not launch a job or write research artifacts.

### 4. Training Monitor

- Provide **Prototype preview** and **Replay Saved Run** modes. In preview mode, step through model sent, local training, update received, and server aggregation for the selected clients. Include a selectable sample interrupted round with an explanation and a retry or reset action. Preview state is local to the UI.
- In saved replay mode, let the evaluator navigate recorded rounds, see actual participants and validation curves, and open the corresponding Results & Reports view. Render only lifecycle details supported by the artifacts in this mode.

### 5. Hospital Workspace

Use one reusable workspace for Hospitals A, B, and C. Provide a clearly labeled readiness preview showing what waiting for the next round would look like from the hospital side.

1. Select Hospital A, B, or C. Show the selected hospital's training sample count, class counts and percentages, and a labeled distribution chart or bar with accessible numeric values. Give an overview of all three hospitals so the evaluator can compare client imbalances. Show partition alpha and seed from the artifact and explain that only training rows were allocated. Flag a minority proportion below 1%.
2. Show the selected hospital's local-only model metrics and threshold from the same matched comparison used in the server view. Label the split as held-out test. Provide saved training status or an unavailable state. Use recorded participation per round, derived from the clients listed in the selected run, and identify which run it came from. A selected hospital is a dashboard filter, with no implied access-control boundary.
3. Use aggregate counts and metrics only. Include no patient browser, record table, CSV upload, individual prediction form, diagnosis, or clinical recommendation.

### 6. Results & Reports

Provide a saved-run selector and a readable run summary covering configuration, results, and limitations. Use the sections below for the artifact-backed experiment history, comparisons, and research evidence.

#### Experiment overview and round history

- Present the saved run type, task, seed, configured/completed rounds, and participating client count where supported. Status should describe saved evidence, such as **Completed run** or **Result unavailable**. Keep historical playback or navigation clearly labeled as saved history.
- For matched sequential FedAvg, show validation loss and ROC-AUC by round with labeled axes and a table or accessible equivalent. Show actual participants, optional client sample counts when present, and recorded uploaded array bytes. Show selected checkpoint/round where recorded, with the selection criterion. The algorithm is Flower FedAvg with sample-count weighting.
- Retain the earlier cardiovascular two-round demonstration as a clearly labeled preliminary validation view. Display its recorded local-only and FedAvg validation metrics at threshold 0.5. Keep it separate from the matched test comparison and the network runs. The older ten-round experiment may be shown only as a separately named run if included.

#### Model evaluation

- Give the **matched held-out FNN comparison** visual priority. Show Centralized FNN, FedAvg, Hospital A only, Hospital B only, and Hospital C only on the common test split for each task. Include test row count, maximum passes per training row, threshold per model, ROC-AUC, average precision, precision, recall, and F1. Include accuracy and a confusion matrix if supported by the relevant artifact. Use the stored test metrics with their stored thresholds. Explain that checkpoints and diabetes thresholds were selected using validation data.
- Show the saved **centralized Logistic Regression baseline** separately, with held-out accuracy, precision, recall, F1, ROC-AUC, and confusion matrix. Label matrix rows as true labels and columns as predictions in class order [0, 1]. Include the split and recorded threshold where available.
- Present recall and precision alongside accuracy, especially for imbalanced diabetes. Do not infer a positive or negative class from a graph color alone. Treat a recorded zero as a valid value and use a distinct unavailable display for missing values.

#### Networked FedAvg and communication

- Treat the localhost gRPC experiments as a separate validation study. For each task, show the recorded seeds, completed rounds, validation ROC-AUC, average precision, binary cross-entropy, and TCP payload bytes where available. Use recorded mean and sample SD, and provide a seed selector if displaying individual round histories. Match seed-to-value arrays exactly. Identify the transport and show per-run or per-round figures only with the corresponding scope.
- Clearly distinguish **uploaded model array bytes before serialization** in the sequential simulation from **measured TCP payload bytes** in the network study. TCP payload includes HTTP/2 and gRPC framing. Preserve integer byte values and label any KiB conversion. Keep TLS-run traffic separate from plaintext runs. Do not use generated estimates or infer per-hospital totals from aggregate data.

#### Privacy and limitations

- Explain that the experiment exchanges individual model updates with the server, with raw training records staying at the simulated clients during the federated run. The server can see individual updates. Shared preprocessing is fitted centrally on simulated training data, and the centralized comparison is a separate research benchmark.
- Show the documented server-authenticated TLS check for diabetes full, seed 42, on localhost if the artifact is available. Describe it as transport evidence with its actual scope. Differential privacy, secure aggregation, and inference-attack evaluations should appear only as unimplemented/unevaluated limitations if mentioned. Avoid privacy scores and guarantees, real hospital deployment claims, and clinical performance claims.

## Artifact map

Paths are relative to the repository root. Inspect the actual shapes before writing types or selectors.

| UI content | Source | Mapping notes |
| --- | --- | --- |
| Client counts and non-IID partition metadata | `results/revised_partition_summary.json` | Index by disease (`cardiovascular` or `diabetes`). Use `clients[].hospital`, `sample_count`, `class_counts`, and disease-level `alpha`, `seed`, `status`. |
| Logistic Regression | `results/revised_v1/cardiovascular/centralized_baseline.json` and `results/revised_v1/diabetes/centralized_baseline_{full,reduced}.json` | Current dashboard uses `metrics` for test results and `confusion_matrix_labels_0_1`. |
| Matched test comparison | `results/revised_v1/matched_fnn/{task}/result.json` | Check `task`; use `test_rows`, `max_passes_per_training_row`, and `models` keys `centralized`, `fedavg`, `hospital_A`, `hospital_B`, `hospital_C`. Read each model's `threshold` and `test`. |
| Matched FedAvg history and selection | `results/revised_v1/matched_fnn/{task}/fedavg/{rounds,result}.json` and `results/revised_v1/matched_fnn/{task}/selection.json` | Round array entries have `round`, `clients`, and `validation_metrics`. Sum recorded `clients[].payload_bytes` only for a complete round. |
| Preliminary cardiovascular demo | `results/revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/cardiovascular/{rounds,result}.json` and `results/revised_v1/local_fnn/cardiovascular/result.json` | Verify round/history agreement and matching `data_sha256` before combining local and FedAvg results. |
| Networked experiments | `results/revised_v1/network_fedavg/summary.json` and `results/revised_v1/network_fedavg/{task}/seed_{seed}/{rounds,result}.json` | Map summary `seeds` in order to `tasks[task]` metric arrays and `tcp_payload_bytes`. Use per-run records for details. |
| TLS evidence | `results/revised_v1/network_fedavg_tls_verified/{summary.json,diabetes_full/seed_42/result.json}` | Use recorded `tls_validation` and documented scope. |
| Provenance and limitations | `docs/dataset-sources.md`, `docs/experiment-protocol.md`, `docs/research-report.md` | Include concise descriptions and make source artifact paths visible in a collapsed details area. |

## Design and behavior

- Aim for a clean academic dashboard with strong typography, restrained color, and consistent cards and tables. Use space and hierarchy to lead from task selection to results. Prioritize charts that answer a question, such as the class imbalance between hospitals or the change in validation loss across rounds.
- Use a warm off-white background, dark navy typography, white surfaces, and teal for primary actions and the global model. Use consistent, labeled blue and amber class encodings. Give the Project Overview more space for the workflow diagram. Use a shared app shell for the other five screens.
- Design for a laptop/projector first and support narrow screens with stacked panels and usable tables. Include keyboard-accessible controls, visible focus, proper headings and labels, sufficient contrast, non-color status cues, and a readable data equivalent for charts.
- Validate artifact data at the loading boundary. Handle missing, invalid, and incomplete artifacts independently so a broken section leaves the others usable. Show a loading state if reads are asynchronous. An empty history has no recorded rounds. A missing field remains unavailable. If split, task, or run identifiers conflict, withhold the affected comparison and show a short actionable message.
- Bundle only allowlisted aggregate artifacts. Do not expose data directories, row indices, raw or processed patient records, checkpoints, private keys, or model updates. Keep frontend checks independent of ML dependencies and do not generate result fixtures for the production UI.

## Delivery and acceptance

- Deliver the frontend, local install/dev/build commands, and instructions for how the frontend discovers or refreshes artifacts. Document the relationship to the Streamlit fallback. Report the checks you actually ran and any limitations.
- Start the frontend with training stopped. Verify the overview, Hospital A/B/C filters, both diabetes representations, baseline and matched comparison, history and participation, and network/privacy panels. Confirm the two diabetes representations share allocation while loading separate metric sets.
- Spot-check all three task selections against their source JSON. Verify the preliminary cardiovascular view remains separate, displayed rounds and seed mappings match the artifacts, and byte labels distinguish the measurement types.
- Exercise missing/malformed artifact states and recorded zero values. Verify keyboard navigation, narrow layout, and production build. Inspect the build contents for the aggregate-only data boundary.
- Verify navigation across all six screens. Exercise setup validation, review and edit, preview progression, the interrupted-round scenario, and retry or reset. Verify that switching to saved replay restores the selected run's recorded data and that preview interactions do not modify artifacts.
- Demo path: open Project Overview, enter the Coordinator Console, configure a cardiovascular experiment, and preview a round. Switch to Hospital A and compare A/B/C distributions. Replay a saved round, open Results & Reports for the matched comparison, switch between diabetes full and reduced, then show the separate network and TLS evidence.
