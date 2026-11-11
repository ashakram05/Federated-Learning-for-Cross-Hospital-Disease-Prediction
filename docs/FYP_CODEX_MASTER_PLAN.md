# FYP Master Plan and Codex Working Instructions
## Project: Federated Learning for Cross-Hospital Disease Prediction

**Purpose:** This document is the working source of truth for using Codex in VS Code to develop the FYP week by week. Read it before making changes. Update it as the project evolves.

**Evaluation 1 deadline:** Approximately one month from the date this plan was created. The exact date must be confirmed by the team/supervisor and recorded in `docs/project-status.md`.

---

# 1. Project objective

Build and evaluate a research prototype for cross-hospital disease prediction using federated learning. Simulate three hospitals (clients) that train collaboratively through a coordinating server without sending their raw training records to that server.

The two disease tasks are separate experiments because their feature spaces and target labels are different:

1. **Cardiovascular disease prediction**
   - Selected dataset source: Kaggle, `sulianova/cardiovascular-disease-dataset`
   - Exact downloaded filename, target column, positive-label mapping, and preprocessing details must be verified from the actual files and existing notebooks. Do not guess.

2. **Diabetes prediction**
   - Selected dataset source: Kaggle, `alexteboul/diabetes-health-indicators-dataset`
   - Intended file: `diabetes_binary_health_indicators_BRFSS2015.csv`
   - Verify the actual filename, feature columns, target column, class mapping, and preprocessing from the repository.

The initial federated approach is **Flower + FedAvg**, with a **Feedforward Neural Network (FNN)** as the first federated model. Logistic Regression remains a baseline and may be used federatively only if a compatible, correctly implemented aggregation approach is deliberately chosen.

The current non-IID plan is three simulated hospital clients per disease using Dirichlet partitioning with **alpha = 0.5**, unless the supervisor/team explicitly approves a change. Keep a reproducible random seed and report client sample counts and class distributions.

The dashboard is a required Evaluation 1 deliverable. It must be developed from Week 1 in parallel with research and backend work. It must connect to actual backend results by the evaluation; do not leave it as a disconnected mock-up.

---

# 2. Non-negotiable engineering and research rules

1. **Inspect before editing.** Start by listing and reading the existing repository structure, README, notebooks, source code, requirements/environment files, Git status, and project documentation. Identify what is already implemented.
2. **Do not overwrite working work.** Preserve existing preprocessing notebooks and outputs. Make small, reviewable changes. If a major refactor seems necessary, explain why and ask before doing it.
3. **Do not fabricate progress or results.** Never label a feature complete unless the code exists and relevant tests or a reproducible run support that status. Never invent metrics, plots, attack results, hospital data, or citations.
4. **No silent changes to research scope.** Do not replace datasets, target labels, model families, alpha, split strategy, privacy methods, or framework without documenting the reason and asking for approval when the change is consequential.
5. **Keep disease tasks separate.** Do not merge the diabetes and cardiovascular datasets into one model or one feature matrix.
6. **Prevent data leakage.** Define the train/validation/test strategy before client partitioning. Held-out test records must not be used to train clients or fit preprocessing. Fit scalers/encoders on training data only, then apply them to validation/test data as appropriate.
7. **Raw data and privacy.** Do not commit large raw datasets or sensitive data to GitHub by default. Check `.gitignore` and repository history before adding data. Keep raw records local to simulated clients during FL training. Do not claim FL alone guarantees privacy.
8. **Reproducibility.** Set and document random seeds; record dataset source, preprocessing, split strategy, client partition method, alpha, model configuration, library versions, and metrics.
9. **Honest dashboard.** Label unavailable data as unavailable. If mock data is used for layout development, visibly mark it as mock/demo data and replace it with real backend outputs before Evaluation 1.
10. **Test and summarize.** After each meaningful change, run relevant tests or a small end-to-end check. Report commands run, results, known failures, and next steps.
11. **No unnecessary complexity.** Prefer the simplest architecture that can be completed and explained in the remaining month. Streamlit is a reasonable dashboard default if the repository has no existing frontend choice. Do not add FastAPI, databases, containers, or infrastructure unless needed.
12. **Do not claim clinical readiness.** This is an academic research prototype using public datasets and simulated hospitals, not a clinically validated medical system.

---

# 3. First action for Codex: repository audit

Before implementing anything, inspect the repository and produce/update these documents:

- `docs/project-status.md` — current state, verified completed work, in-progress work, blocked work, unknowns, and Evaluation 1 date.
- `docs/architecture.md` — current architecture, existing files and planned data flow. Distinguish implemented components from proposed components.
- `docs/experiment-protocol.md` — datasets, target columns, preprocessing, split policy, hospital partition method, model setup, metrics, and reproducibility details. Mark unverified details as `TODO — VERIFY`; do not guess.
- `docs/weekly-log.md` — dated log of changes, tests, results, blockers, and next steps.

Use the actual existing directory layout where possible. Do not create a parallel structure just because this plan names a file. If a document already exists, update it rather than duplicating it.

The audit must answer:
- Which preprocessing steps are actually complete for each dataset?
- What exact files and notebooks implement them?
- Are the target columns and label mappings verified?
- Are data splits already created? If so, how?
- Are hospital partitions already generated?
- Are centralized or local baselines implemented?
- Is Flower installed and is any server/client code present?
- Does any FNN model already exist?
- Is there already a dashboard?
- Which tests or runs have been executed, and what evidence exists?
- What is the current Git status? Are raw datasets accidentally tracked?
- What are the three biggest risks to Evaluation 1?

Do not begin large-scale coding until this audit is complete. If you discover a critical unknown, continue with safe work that does not depend on it and clearly ask for the missing decision.

---

# 4. Four-week plan to Evaluation 1

The goal is a credible **end-to-end prototype plus research evidence**, not a collection of disconnected screens. This is a proposed schedule; Codex must adapt it to verified repository progress and the confirmed deadline.

## Week 1 — Audit, data integrity, hospital simulation, dashboard skeleton

### Research and data
- Audit both selected datasets and existing preprocessing notebooks.
- Verify file names, row/column counts, target column, class labels, missing values, duplicates, feature types, and any class imbalance.
- Preserve the existing preprocessing work unless a specific bug is demonstrated.
- Define a defensible split strategy. Keep the held-out test set out of client training.
- Generate three simulated hospital partitions for each disease using Dirichlet alpha = 0.5, if not already implemented.
- Use fixed random seeds and save partition metadata. Avoid duplicating raw datasets unnecessarily.
- Create plots/tables showing each client's sample count and class distribution.
- Add an IID partition only if the non-IID pipeline is stable and time permits.

### Backend
- Identify the intended common preprocessing/model input pipeline for each disease.
- Train at least one centralized baseline for each disease if not already done.
- Save metrics and model configuration to structured files, not just notebook output.

### Dashboard
- Start the dashboard in Week 1.
- Build a simple, usable layout for:
  - selecting the disease task;
  - viewing Hospital A, B, and C;
  - showing client sample counts/class distributions;
  - showing training status and available metrics;
  - showing the central server/global model area.
- Mock values may be used only to build the layout; clearly label them as mock and do not present them as results.

### Week 1 exit criteria
- Existing work audited and documented.
- Both dataset schemas and target mappings verified, or specific blockers documented.
- Three-client partitions generated for each disease, or a clear blocker documented.
- Centralized baseline results exist or a documented reason explains the delay.
- Dashboard launches locally and has a clear structure.
- `docs/weekly-log.md` records evidence and next actions.

## Week 2 — Local baselines and end-to-end Flower/FedAvg prototype

### Backend and experiments
- Implement or complete the FNN in a framework compatible with parameter aggregation through Flower FedAvg.
- Ensure all clients use the same model architecture and compatible parameter shapes.
- Implement three simulated clients and the coordinating server.
- Keep raw training data in each simulated client; exchange model parameters/updates needed for aggregation, not raw records.
- Run a short end-to-end FL experiment first (few clients/rounds/epochs), then increase only after it works.
- Save per-round training history and final evaluation metrics.
- Train local-only baselines on the respective client partitions to support a fair comparison.
- Keep test data held out from all client training and model selection.

### Dashboard integration
- Connect the dashboard to actual configuration, client status, round history, and saved metrics where available.
- Replace mock data with real backend data as each component becomes available.
- Display honest statuses such as `Not run`, `Running`, `Completed`, or `Failed`.

### Week 2 exit criteria
- A reproducible Flower/FedAvg run completes for at least one disease end-to-end; aim to support both diseases by the end of the week.
- Three client identities are visible and their round participation is recorded.
- The dashboard shows real status/history from the backend.
- Errors, commands, and remaining blockers are documented.

## Week 3 — Compare results and complete the useful dashboard

### Research
- Run comparable centralized, local-only, and federated experiments for each disease.
- Use suitable classification metrics: accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC when class labels/probabilities support it.
- Report class balance and explain why accuracy alone may be misleading.
- Compare performance across training rounds and note limitations caused by non-IID client distributions.
- Track communication information that can actually be measured (e.g., model parameter/update size and number of rounds). Do not invent network latency or bandwidth measurements.
- Draft the experiment setup, initial results, limitations, and related-work notes with verified citations.

### Dashboard
- Add actual centralized-versus-federated comparisons.
- Add global model metrics, per-client summaries, training-round history, and basic communication statistics.
- Show disease/task selection and clearly separate diabetes from cardiovascular results.
- Ensure the dashboard can load saved results even if training is not currently running.
- Check labels, error states, missing results, and readability.

### Week 3 exit criteria
- Initial results are reproducible and saved.
- Dashboard shows real metrics from both disease experiments where available.
- Research notes explain the setup, observed results, and limitations without overstating conclusions.
- A complete demo flow is documented.

## Week 4 — Stabilize, validate, document, rehearse

- Run the core experiments again from documented commands/configurations.
- Fix high-priority bugs and test the full path from dataset/configuration to clients, server, saved results, and dashboard.
- Verify that no held-out test data is used during training.
- Check the repository for accidentally tracked raw data, secrets, local paths, or generated files that should be ignored.
- Prepare an architecture diagram, experiment flow diagram, results tables/plots, and clear list of completed vs planned work.
- Prepare a short demo script and Evaluation 1 presentation.
- Document known limitations and future work.
- Do not squeeze in a risky rewrite or advanced privacy feature at the expense of a stable demo.

### Week 4 exit criteria
- End-to-end demo works on the development machine using documented steps.
- Both dashboard views are usable and show real results/status, not unlabelled mock values.
- Metrics can be traced to saved experiment outputs.
- The proposal/methodology, implementation and presentation agree with each other.
- Remaining work is clearly listed and not falsely marked complete.

---

# 5. Dashboard acceptance criteria

The dashboard is required before Evaluation 1. At minimum it should provide:

## Hospital/client view
- Hospital A, B, or C selection.
- Disease task selection: cardiovascular or diabetes.
- Client sample count and class distribution.
- Local training status and relevant local metrics.
- Federated round participation/status.
- Clear explanation that these are simulated hospitals.
- No raw client records displayed by default.

## Central server view
- Federated training status.
- Number of simulated clients and current/completed round.
- Global model metrics from actual evaluation output.
- Centralized, local-only, and federated comparison where results exist.
- Communication statistics supported by recorded data.
- Privacy section marked `Not implemented`, `In progress`, or showing measured results as appropriate.

## General
- The dashboard must launch using documented commands.
- No fabricated values presented as experiment results.
- Missing values and failed runs handled gracefully.
- Dashboard must not imply that FL itself guarantees privacy.
- Prefer simple, explainable UI over visual polish that delays backend integration.

---

# 6. Research protocol and methodological safeguards

Codex must verify these from the existing work and record decisions in `docs/experiment-protocol.md`:

- Exact dataset files and versions.
- Exact target columns and positive-label mappings.
- Feature columns and preprocessing transformations.
- Train/validation/test split strategy and random seed.
- Whether splitting is performed before client partitioning and how preprocessing avoids leakage.
- Dirichlet alpha and partitioning implementation.
- Client dataset sizes and label distributions.
- Model architecture and hyperparameters.
- Flower version and API used.
- Number of clients, communication rounds, local epochs, and batch size.
- Metrics, aggregation method, and model-selection strategy.
- How model updates and communication size are measured.
- Limitations and any imbalance between client distributions.

Privacy work is part of the larger research direction, but do not falsely claim privacy guarantees. Membership inference, gradient leakage, differential privacy, secure aggregation, and encryption are distinct ideas. Implement and report them only when the threat model and method are defined and the work is actually tested. Do not invent privacy attack results to fill the dashboard.

---

# 7. Suggested repository documentation

Use the existing repository layout when possible. If no suitable documentation directory exists, create:

```text
docs/
  project-status.md
  architecture.md
  experiment-protocol.md
  weekly-log.md
  evaluation-1-demo.md
```

Keep generated results separate from raw datasets. Follow the existing project structure if it is already sensible. Avoid committing large raw data files unless the team deliberately chooses an appropriate data-hosting method and confirms licensing/size constraints.

---

# 8. Weekly Codex workflow prompt

At the start of each week, paste the following prompt into Codex. Replace `[WEEK NUMBER]` with 1, 2, 3, or 4.

---

You are working in my existing VS Code repository for my Final Year Project, **“Federated Learning for Cross-Hospital Disease Prediction.”** Follow `FYP_CODEX_MASTER_PLAN.md` as the project plan.

This is Week **[WEEK NUMBER]** of the four-week plan before Evaluation 1.

## Mandatory process

1. Inspect the repository before changing anything. Read `FYP_CODEX_MASTER_PLAN.md`, `README`, `docs/project-status.md`, `docs/architecture.md`, `docs/experiment-protocol.md`, `docs/weekly-log.md`, relevant notebooks and source files. If any file does not exist, note that and create/update it only when appropriate.
2. Inspect Git status and preserve existing user changes. Do not discard, reset, or overwrite user work.
3. Summarize what is genuinely complete, in progress, blocked, and not started, using code/test/output evidence. Do not infer completion from a filename alone.
4. Compare current progress with the exit criteria for this week and all earlier weeks. Do not blindly redo work that is already correct.
5. Identify the highest-priority tasks that fit the remaining time. Work on implementation, not only planning. Prioritize the working end-to-end prototype and dashboard connected to real outputs.
6. Make small, focused changes. Keep diabetes and cardiovascular tasks separate. Do not change datasets, target mappings, alpha, model scope, or methodology silently.
7. Run relevant tests or the smallest meaningful reproducible run after changes. If a command cannot run because of missing dependencies, data, permissions, or compute, report the exact blocker and do not claim success.
8. Update the documentation after work:
   - `docs/project-status.md`: current verified status and blockers.
   - `docs/weekly-log.md`: date, changes made, files changed, commands/tests run, actual outcomes, and next steps.
   - `docs/experiment-protocol.md` and `docs/architecture.md` if a verified methodological or architectural decision changes.
9. Do not fabricate results, metrics, citations, completed features, privacy guarantees, or progress percentages. Clearly label mock dashboard data and replace it with real outputs before Evaluation 1.
10. Do not add complex infrastructure unless it is needed. Avoid unrelated refactoring and do not overwrite existing preprocessing notebooks.
11. At the end, provide:
    - a concise status summary;
    - files created/changed;
    - work completed with evidence;
    - tests/commands run and their outcomes;
    - known bugs/blockers;
    - tasks remaining for Evaluation 1;
    - the five highest-priority next actions.
12. If a critical decision is missing, ask a concise question, but continue safe independent tasks instead of stopping the entire workflow.

Start with the audit and current evidence, then implement the highest-priority tasks for Week [WEEK NUMBER].

---

# 9. How to use this plan

1. Save this file at the repository root as `FYP_CODEX_MASTER_PLAN.md`.
2. Commit or back it up once you are satisfied with it.
3. In Codex, first ask it to **audit the repository and establish the real current status**. Do not immediately ask it to implement Week 2 if the Week 1 prerequisites are missing.
4. At the start of each week, use the weekly prompt above with the correct week number.
5. Review the diff and the actual test outputs before accepting changes.
6. Keep a separate record of decisions approved by your supervisor.
7. If the Evaluation 1 date changes, update the deadline and re-plan based on remaining days.

## Current unknowns that must not be guessed

- Exact Evaluation 1 date.
- Exact cardiovascular CSV filename, target column, and label mapping.
- Whether both preprocessing pipelines are complete and verified.
- Current implementation status of hospital partitioning, baselines, Flower server/clients, and dashboard.
- Final model hyperparameters and experiment settings.
- Which privacy method(s) can realistically be implemented before Evaluation 1.
- Team member task assignments and supervisor-approved scope.

**The rule for every week:** implement the highest-value work that is supported by the actual repository, test it, document the evidence, and keep the dashboard and research moving together.
