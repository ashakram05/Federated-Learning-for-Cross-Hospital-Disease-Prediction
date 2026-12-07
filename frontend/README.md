# CareFL frontend

CareFL is the Evaluation 1 web frontend for this project. It walks an evaluator
through the intended system: project overview, coordinator console, experiment
setup, training monitor, hospital workspace, and results. Research views read
saved aggregate results from `results/`. Coordinator and hospital workflows
that would need a future backend run as local, clearly labelled previews.

The built app is static. It needs no Python, training run, database, API, or
credentials.

## Run it

Requires Node.js 20 or later. From this `frontend/` folder in PowerShell:

```powershell
npm install
npm run dev        # stage results, then open the printed http://localhost URL
```

Production build and local preview:

```powershell
npm run build      # stage results, type-check, build to dist/, check build contents
npm run preview    # serve dist/ at http://localhost:4173
npm test           # parser, staging and workflow checks against the real results/
```

The app uses hash URLs (`#/results?task=diabetes_full`), so `dist/` works from
any static host or sub-folder.

## How results reach the app

`npm run stage` runs [scripts/stage-artifacts.mjs](scripts/stage-artifacts.mjs).
It copies an explicit allowlist of aggregate JSON files from `../results/` into
`public/artifacts/` and writes `public/artifacts/manifest.json`, which records
each file as `staged`, `missing`, or `rejected`. `npm run dev` and `npm run build`
run staging first, so the app always reflects the current `results/` folder.

To refresh after a new experiment, save its JSON under `results/` at the expected
path and run `npm run stage`, or restart `npm run dev`. Source files in
`results/` are only read, never changed. `public/artifacts/` is Git-ignored.

Staging refuses any file that is not valid JSON, is over 512 KiB, or contains a
numeric list longer than 1,000 values, which would suggest model weights or
per-row data. After every build, [scripts/check-build.mjs](scripts/check-build.mjs)
fails if `dist/` contains anything other than app code and allowlisted
artifacts. CSV, checkpoint, and key files are always rejected.

| Results view | Source under `results/` | Present now |
| --- | --- | --- |
| Hospital class counts, α, seed | `revised_partition_summary.json` | Yes |
| Logistic Regression baselines | `revised_v1/{cardiovascular,diabetes}/centralized_baseline*.json` | Yes |
| Standalone centralized FNN | `revised_v1/fnn/{task}/result.json` | Yes |
| Preliminary cardiovascular demo | `revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/…`, `revised_v1/local_fnn/cardiovascular/result.json` | Yes |
| Earlier 10-round cardiovascular run | `revised_v1/fedavg/cardiovascular_10_rounds/` | Yes |
| Matched held-out FNN comparison | `revised_v1/matched_fnn/{task}/result.json`, `…/selection.json`, `…/fedavg/{rounds,result}.json` | Yes |
| Networked FedAvg (gRPC) | `revised_v1/network_fedavg/summary.json`, `…/{task}/seed_{n}/{rounds,result}.json` | Yes (seeds 42–44) |
| TLS evidence | `revised_v1/network_fedavg_tls_verified/…` | Yes (diabetes full, seed 42) |

Missing files appear in the UI as **Result unavailable**, with the expected path.
Other sections keep working. The parsers for the matched, network, and TLS files
read the saved files' own field names, and `npm test` checks them against the
real files. Values the files do not record, such as the mean and SD of network
TCP bytes or per-round network bytes, show as *Unavailable* and are not computed.

## Behaviour notes

- **Loading boundary.** Every artifact passes through a validator in
  [src/lib/parse.ts](src/lib/parse.ts). Broken structure shows an error for that
  section only. A missing optional field shows *Unavailable*, and a recorded
  zero shows `0.000`.
- **Cross-checks.** A round file must match the history in its run record. The
  preliminary comparison requires equal train and validation data hashes for
  the local and FedAvg records. A matched result must name the selected task,
  and the FedAvg selected round in `selection.json` must equal the one in the
  run record.
  If a check fails, the comparison is withheld and a short message explains why.
- **Shared selections.** Task, hospital, run, and monitor mode live in the URL.
  Changing the task clears the run, so no screen shows another task's data.
- **Previews.** Setup, the training-monitor preview (including the interrupted
  round), and hospital readiness use React state only. They write nothing and
  produce no metrics.

## Relationship to the Streamlit dashboard

`dashboard.py` at the repository root remains the reference and fallback. It
reads the same files directly from `results/`. Use it if Node.js is not
available:

```powershell
& .\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

`carefl_prototype.html` is an older visual mock-up with synthetic numbers. It
is not connected to research results.
