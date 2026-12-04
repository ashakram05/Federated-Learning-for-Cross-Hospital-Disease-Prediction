import { FlowDiagram } from "../components/FlowDiagram";
import { Brand, PrototypeStrip } from "../components/Shell";
import { Badge, StatTile } from "../components/ui";
import { useArtifact, useManifest } from "../lib/artifacts";
import { fmtInt } from "../lib/format";
import { parseBaseline, parsePartitionSummary, type Hospital } from "../lib/parse";
import { listRuns, runAvailable } from "../lib/runs";
import { useApp } from "../lib/state";
import { PARTITION_PATH, TASKS, TASK_IDS } from "../lib/tasks";

/** Headline numbers, all read from saved artifacts. */
function HeadlineStats() {
  const summary = useArtifact(PARTITION_PATH, parsePartitionSummary);
  const lr = useArtifact(TASKS.cardiovascular.baselinePath, parseBaseline);
  const manifest = useManifest();
  const m = manifest.status === "ok" ? manifest.data : null;
  const savedRuns = m ? TASK_IDS.flatMap((t) => listRuns(t, m)).filter((r) => runAvailable(r, m)).length : null;
  const rows = (d: "cardiovascular" | "diabetes") =>
    summary?.status === "ok" && summary.data[d] ? fmtInt(summary.data[d]!.clients.reduce((a, c) => a + c.sample_count, 0)) : null;
  const auc = lr?.status === "ok" ? lr.data.test.roc_auc : null;
  return (
    <section className="stats-strip" aria-label="Project at a glance (saved experiments)">
      <StatTile icon="✚" label="Simulated hospitals" value="3" sub="A, B and C · non-IID class balance" tone="teal" />
      <StatTile icon="♥" label="Cardiovascular training rows" value={rows("cardiovascular")} sub="Split across the three hospitals" />
      <StatTile icon="◍" label="Diabetes training rows" value={rows("diabetes")} sub="Shared by full and reduced features" />
      <StatTile icon="↻" label="Saved FedAvg runs" value={savedRuns === null ? null : String(savedRuns)} sub="Replayable round by round" />
      <StatTile icon="▲" label="Cardio baseline ROC-AUC" value={auc === null ? null : auc.toFixed(3)} sub="Logistic Regression · held-out test" />
    </section>
  );
}

export function Overview() {
  const { href } = useApp();
  const summary = useArtifact(PARTITION_PATH, parsePartitionSummary);
  const rowsByHospital: Partial<Record<Hospital, string>> = {};
  if (summary?.status === "ok") for (const c of summary.data.cardiovascular?.clients ?? []) rowsByHospital[c.hospital] = `${fmtInt(c.sample_count)} cardio rows`;

  return (
    <div className="overview">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <div className="hero-bg" aria-hidden="true" />
      <header className="overview-top">
        <Brand />
        <PrototypeStrip />
      </header>
      <main id="main" tabIndex={-1}>
        <section className="hero">
          <div className="hero-text">
            <p className="eyebrow">
              <span className="pulse-dot" aria-hidden="true" /> Final-year research project
            </p>
            <h1>
              Federated learning for <em>cross-hospital</em> disease prediction
            </h1>
            <p className="lead">
              Can three hospitals train one disease-prediction model without pooling their patient records? CareFL compares a centralized model,
              models trained by each hospital alone, and a federated model, using public datasets split across three simulated hospitals with
              deliberately unequal class balance.
            </p>
            <div className="actions">
              <a className="btn primary lg" href={href("coordinator")}>
                Open Coordinator Console <span aria-hidden="true">→</span>
              </a>
              <a className="btn lg" href={href("hospital", { hospital: "A" })}>
                Open Hospital Workspace
              </a>
            </div>
            <a className="btn link" href={href("results", { task: "cardiovascular", section: "evaluation" })}>
              View saved cardiovascular results →
            </a>
          </div>
          <FlowDiagram phase="loop" rowsByHospital={rowsByHospital} />
        </section>

        <HeadlineStats />

        <section className="how" aria-labelledby="how-title">
          <h2 id="how-title">One federated round</h2>
          <ol className="steps">
            <li>
              <span className="step-n">1</span>
              <strong>Send</strong>
              <p>The server sends the current global model to every participating hospital.</p>
            </li>
            <li>
              <span className="step-n">2</span>
              <strong>Train locally</strong>
              <p>Each hospital trains on its own training rows. The rows never leave the hospital.</p>
            </li>
            <li>
              <span className="step-n">3</span>
              <strong>Return updates</strong>
              <p>Each hospital sends only its updated model weights back to the server.</p>
            </li>
            <li>
              <span className="step-n">4</span>
              <strong>Average</strong>
              <p>FedAvg combines the updates, weighting each by its hospital's sample count.</p>
            </li>
          </ol>
        </section>

        <section className="grid three overview-cards" aria-label="About this prototype">
          <div className="card">
            <h2>What is real here</h2>
            <p>
              <Badge kind="saved" /> views read saved aggregate outputs from the research pipeline: hospital class counts, centralized
              baselines and recorded FedAvg rounds. Nothing is retrained in the browser.
            </p>
            <p>
              <Badge kind="preview" /> views show how a coordinator or hospital would use a future system. They run in local UI state only
              and produce no metrics.
            </p>
          </div>
          <div className="card">
            <h2>Data and protocol</h2>
            <ul className="plain">
              {TASK_IDS.map((t) => (
                <li key={t}>
                  <strong>{TASKS[t].label}</strong> · {TASKS[t].features} features
                  <br />
                  <span className="muted small">{TASKS[t].dataset}</span>
                </li>
              ))}
            </ul>
            <p className="small muted">
              Each dataset has one published Kaggle version; the local files are pinned by SHA-256 but not yet matched to it. The diabetes class
              definition (where prediabetes falls) is unverified. Details are in Results &amp; Reports under Data &amp; provenance.
            </p>
            <p className="small">
              Revised v1 (the project's split protocol, not a dataset release): group-disjoint train/validation/test splits, shared preprocessing
              fitted on training data only, and a Dirichlet (α = 0.5) non-IID allocation of training rows to Hospitals A, B and C.
            </p>
          </div>
          <div className="card">
            <h2>Limits</h2>
            <ul className="plain small">
              <li>Hospitals A, B and C are simulated partitions of public benchmark data, not real institutions.</li>
              <li>No clinical validation. Outputs are not diagnoses or recommendations.</li>
              <li>The server sees each hospital's individual model update. Differential privacy and secure aggregation are not implemented.</li>
              <li>Results are preliminary single-seed experiments unless stated otherwise.</li>
            </ul>
          </div>
        </section>
        <footer className="overview-foot small muted">CareFL · academic research prototype · simulated hospitals · public datasets · no clinical validation</footer>
      </main>
    </div>
  );
}
