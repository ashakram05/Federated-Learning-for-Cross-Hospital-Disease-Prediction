import { useEffect, useState } from "react";
import { bytesLabel, RoundCharts, RoundTable, RunSummary, TrafficTable, useRun } from "../components/run";
import { PageHead } from "../components/Shell";
import { ArtifactView, Badge, Card, ConfusionMatrix, KeyValues, METRIC_COLUMNS, MetricsTable, Notice, Sources, StatTile, Val, type MetricRow } from "../components/ui";
import { useArtifact, useManifest } from "../lib/artifacts";
import { fmtBytes, fmtInt } from "../lib/format";
import {
  MATCHED_MODELS,
  parseBaseline,
  parseFnn,
  parseLocalFnn,
  parseMatched,
  parseNetworkSummary,
  parseRunResult,
  seedSeries,
  type MatchedModel,
  type NetworkSummary,
} from "../lib/parse";
import { KIND_LABEL, listRuns, pickRun, PRELIM_RUN_ID, runAvailable } from "../lib/runs";
import { useApp } from "../lib/state";
import { LOCAL_FNN_PATH, matchedPath, NETWORK_SUMMARY_PATH, PARTITION_PATH, TASKS, TLS_RESULT_PATH, TLS_SUMMARY_PATH, type TaskId } from "../lib/tasks";

const SECTIONS = [
  { id: "history", label: "Experiment & rounds" },
  { id: "evaluation", label: "Model evaluation" },
  { id: "preliminary", label: "Preliminary demo" },
  { id: "network", label: "Network & communication" },
  { id: "privacy", label: "Privacy & limitations" },
  { id: "provenance", label: "Data & provenance" },
];

// ---- Experiment overview and round history -----------------------------------

function History() {
  const { task, runId, set } = useApp();
  const manifest = useManifest();
  const m = manifest.status === "ok" ? manifest.data : null;
  const runs = listRuns(task, m);
  const run = pickRun(task, runId, m);
  const loaded = useRun(run);
  return (
    <Card id="history" title="Experiment overview and round history" badge={<Badge kind="saved">Saved history</Badge>}>
      <label className="field inline">
        <span>Saved run</span>
        <select value={run?.id ?? ""} onChange={(e) => set({ run: e.target.value })}>
          {runs.map((r) => (
            <option key={r.id} value={r.id}>
              {r.label}
              {runAvailable(r, m) ? "" : " (unavailable)"}
            </option>
          ))}
        </select>
      </label>
      {run && (
        <>
          <p className="small muted">
            {KIND_LABEL[run.kind]}. {run.note}
          </p>
          <ArtifactView loaded={loaded} what={run.label}>
            {(d) => (
              <>
                <RunSummary run={run} d={d} />
                <RoundCharts d={d} />
                <RoundTable d={d} bytes={run.bytes} />
                <p className="small muted">{bytesLabel(run.bytes)}. Values are recorded integers; KiB = bytes ÷ 1024.</p>
              </>
            )}
          </ArtifactView>
          <Sources paths={[run.resultPath, run.roundsPath, ...(run.selectionPath ? [run.selectionPath] : [])]} />
        </>
      )}
    </Card>
  );
}

// ---- Model evaluation ----------------------------------------------------------

const MODEL_LABEL: Record<MatchedModel, string> = {
  centralized: "Centralized FNN",
  fedavg: "FedAvg (federated)",
  hospital_A: "Hospital A only",
  hospital_B: "Hospital B only",
  hospital_C: "Hospital C only",
};

function MatchedComparison({ task }: { task: TaskId }) {
  const t = TASKS[task];
  const loaded = useArtifact(matchedPath(task), parseMatched);
  return (
    <Card
      title="Matched held-out FNN comparison"
      subtitle="Same FNN, common test split, matched training budget: centralized vs FedAvg vs each hospital alone."
      badge={<Badge kind="saved" />}
      className="priority"
      level={3}
    >
      <ArtifactView loaded={loaded} what="The matched held-out comparison">
        {(mt) => {
          if (mt.task && mt.task !== task) {
            return (
              <Notice kind="error" title="Task mismatch.">
                The file records task "{mt.task}" but was loaded for "{task}". Comparison withheld; re-run staging after checking the file.
              </Notice>
            );
          }
          const rows: MetricRow[] = MATCHED_MODELS.map((k) => ({
            label: MODEL_LABEL[k],
            threshold: mt.models[k]?.threshold ?? null,
            metrics: mt.models[k]?.test ?? null,
            highlight: k === "fedavg",
          }));
          return (
            <>
              <KeyValues
                items={[
                  ["Task", t.label],
                  ["Split", "Held-out test"],
                  ["Test rows", <Val v={mt.test_rows} int />],
                  ["Max passes per training row", <Val v={mt.max_passes_per_training_row} digits={0} />],
                ]}
              />
              <MetricsTable caption={`Held-out test metrics, ${t.label}. Each model uses its own stored threshold.`} rows={rows} />
              <p className="small">
                Checkpoints{t.disease === "diabetes" ? " and decision thresholds" : ""} were selected on the validation split; the test split was
                used only for these final numbers. Read recall and precision alongside accuracy
                {t.disease === "diabetes" ? ": the diabetes classes are imbalanced, so accuracy alone overstates performance" : ""}.
              </p>
              <details>
                <summary>Confusion matrices</summary>
                <div className="grid three">
                  {MATCHED_MODELS.map((k) => (
                    <ConfusionMatrix key={k} m={mt.models[k]?.test?.confusion ?? null} title={MODEL_LABEL[k]} classLabels={t.classLabels} />
                  ))}
                </div>
              </details>
            </>
          );
        }}
      </ArtifactView>
      <Sources paths={[matchedPath(task)]} />
    </Card>
  );
}

function Baselines({ task }: { task: TaskId }) {
  const t = TASKS[task];
  const lr = useArtifact(t.baselinePath, parseBaseline);
  const fnn = useArtifact(t.fnnPath, parseFnn);
  return (
    <div className="grid two">
      <Card title="Centralized Logistic Regression baseline" subtitle="Fixed configuration, trained on the pooled training split." badge={<Badge kind="saved" />} level={3}>
        <ArtifactView loaded={lr} what="The Logistic Regression baseline">
          {(b) => (
            <>
              <MetricsTable caption={`Held-out test split${b.split_rows.test !== null ? ` (${fmtInt(b.split_rows.test)} rows)` : ""}`} rows={[{ label: "Logistic Regression", threshold: b.threshold, metrics: b.test }]} columns={METRIC_COLUMNS.filter((c) => c.key !== "average_precision")} />
              <ConfusionMatrix m={b.test.confusion} title="Logistic Regression, held-out test" classLabels={t.classLabels} />
              {b.selection && <p className="small muted">{b.selection}</p>}
            </>
          )}
        </ArtifactView>
        <Sources paths={[t.baselinePath]} />
      </Card>
      <Card
        title="Centralized FNN (standalone run)"
        subtitle="Earlier 20-epoch run of the shared FNN. Not the matched comparison: its training budget is not matched to the federated runs."
        badge={<Badge kind="saved" />}
        level={3}
      >
        <ArtifactView loaded={fnn} what="The standalone centralized FNN result">
          {(f) => (
            <>
              <MetricsTable caption={`Held-out test split${f.split_rows.test !== null ? ` (${fmtInt(f.split_rows.test)} rows)` : ""}, selected epoch ${f.selected_epoch ?? "unrecorded"}`} rows={[{ label: "Centralized FNN", threshold: f.threshold, metrics: f.test }]} />
              <ConfusionMatrix m={f.test.confusion} title="Centralized FNN, held-out test" classLabels={t.classLabels} />
              {f.selection && <p className="small muted">{f.selection}</p>}
            </>
          )}
        </ArtifactView>
        <Sources paths={[t.fnnPath]} />
      </Card>
    </div>
  );
}

// ---- Preliminary cardiovascular demonstration ---------------------------------

const VALIDATION_COLUMNS = [
  { key: "roc_auc" as const, label: "ROC-AUC" },
  { key: "average_precision" as const, label: "Avg. precision" },
  { key: "precision" as const, label: "Precision" },
  { key: "recall" as const, label: "Recall" },
  { key: "f1" as const, label: "F1" },
  { key: "binary_crossentropy" as const, label: "Loss" },
];

function Preliminary() {
  const { task, set } = useApp();
  const manifest = useManifest();
  const m = manifest.status === "ok" ? manifest.data : null;
  const run = task === "cardiovascular" ? listRuns(task, m).find((r) => r.id === PRELIM_RUN_ID) ?? null : null;
  const fed = useRun(run);
  const local = useArtifact(run ? LOCAL_FNN_PATH : null, parseLocalFnn);
  return (
    <Card
      id="preliminary"
      title="Preliminary cardiovascular demonstration"
      subtitle="Two-round FedAvg run vs local-only models, 19 November 2026. Validation split only; separate from the matched test comparison and the network runs."
      badge={<Badge kind="prelim" />}
    >
      {!run ? (
        <p>
          This demonstration exists for cardiovascular disease only.{" "}
          <button className="linkish" onClick={() => set({ task: "cardiovascular" })}>
            Switch to cardiovascular
          </button>
        </p>
      ) : (
        <ArtifactView loaded={fed} what="The preliminary FedAvg run">
          {(d) => (
            <ArtifactView loaded={local} what="The preliminary local-only results">
              {(l) => {
                const a = l.data_sha256, b = d.result.data_sha256;
                if (!a || !b || a.train !== b.train || a.validation !== b.validation) {
                  return (
                    <Notice kind="error" title="Different data.">
                      The local-only and FedAvg records list different train/validation data hashes, so they are not compared. Re-run both on the same split.
                    </Notice>
                  );
                }
                const last = d.rounds[d.rounds.length - 1];
                return (
                  <>
                    <MetricsTable
                      caption={`Validation split (${l.validation_rows !== null ? fmtInt(l.validation_rows) : "?"} rows), threshold ${l.threshold ?? "?"}`}
                      columns={VALIDATION_COLUMNS}
                      rows={[
                        ...l.hospitals.map((h) => ({ label: `Hospital ${h.hospital} only`, threshold: l.threshold, metrics: h.validation })),
                        { label: `FedAvg after round ${last?.round ?? "?"}`, threshold: d.result.threshold, metrics: last?.validation ?? null, highlight: true },
                      ]}
                    />
                    <p className="small">
                      Local models: {l.epochs ?? "?"} epochs, {l.optimizer_state ?? "optimizer state unrecorded"}. FedAvg: {d.rounds.length} rounds of{" "}
                      {d.result.local_epochs ?? "?"} local epoch, {d.result.optimizer_state ?? "optimizer state unrecorded"}.
                      {l.hospitals.map((h) => {
                        const cm = h.validation.confusion;
                        if (!cm) return null;
                        const only = cm[0][1] + cm[1][1] === 0 ? 0 : cm[0][0] + cm[1][0] === 0 ? 1 : null;
                        return only === null ? null : ` Hospital ${h.hospital}'s model predicts every validation row as class ${only}.`;
                      })}
                    </p>
                  </>
                );
              }}
            </ArtifactView>
          )}
        </ArtifactView>
      )}
      {run && <Sources paths={[run.resultPath, run.roundsPath, LOCAL_FNN_PATH]} />}
    </Card>
  );
}

// ---- Networked FedAvg -----------------------------------------------------------

const NETWORK_METRICS: { key: string; label: string; kind: "int" | "metric" | "bytes" }[] = [
  { key: "roc_auc", label: "Validation ROC-AUC", kind: "metric" },
  { key: "average_precision", label: "Validation avg. precision", kind: "metric" },
  { key: "binary_crossentropy", label: "Validation binary cross-entropy", kind: "metric" },
  { key: "tcp_payload_bytes", label: "TCP payload bytes, whole run (all hospitals, both directions)", kind: "bytes" },
];

function cell(v: number | null, kind: "int" | "metric" | "bytes") {
  if (v === null) return <span className="na">Unavailable</span>;
  if (kind === "bytes") return Number.isInteger(v) ? fmtBytes(v) : <span className="na">Not an integer</span>;
  if (kind === "int") return fmtInt(v);
  return v.toFixed(4);
}

function NetworkTable({ s, task }: { s: NetworkSummary; task: TaskId }) {
  const entry = s.tasks[task];
  if (!entry) return <p className="na">No networked runs recorded for {TASKS[task].label.toLowerCase()} in the summary.</p>;
  return (
    <div className="table-wrap" tabIndex={0} role="region" aria-label="Network runs by seed">
      <table>
        <caption>
          Networked FedAvg, {TASKS[task].label}, validation split. One column per recorded seed; mean and sample SD are the recorded values
          ("Unavailable" where the summary records none).
        </caption>
        <thead>
          <tr>
            <th scope="col">Measure</th>
            {s.seeds.map((seed) => (
              <th key={seed} scope="col" className="numcol">
                Seed {seed}
              </th>
            ))}
            <th scope="col" className="numcol">Mean</th>
            <th scope="col" className="numcol">Sample SD</th>
          </tr>
        </thead>
        <tbody>
          {NETWORK_METRICS.map((metric) => {
            const series = seedSeries(s, entry, metric.key);
            return (
              <tr key={metric.key}>
                <th scope="row">{metric.label}</th>
                {series?.mismatch ? (
                  <td colSpan={s.seeds.length} className="na">
                    Withheld: {series.mismatch}
                  </td>
                ) : (
                  s.seeds.map((seed, i) => (
                    <td key={seed} className="numcol small">
                      {cell(series?.values?.[i] ?? null, metric.kind)}
                    </td>
                  ))
                )}
                <td className="numcol small">{cell(series?.mean ?? null, metric.kind === "int" ? "metric" : metric.kind)}</td>
                <td className="numcol small">{cell(series?.sd ?? null, metric.kind === "int" ? "metric" : metric.kind)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function NetworkSeedHistory({ task }: { task: TaskId }) {
  const manifest = useManifest();
  const m = manifest.status === "ok" ? manifest.data : null;
  const runs = listRuns(task, m).filter((r) => r.kind === "network");
  const [seedRun, setSeedRun] = useState<string | null>(null);
  const run = runs.find((r) => r.id === seedRun) ?? runs[0] ?? null;
  const loaded = useRun(run);
  if (runs.length === 0) return <p className="small muted">No per-seed round histories saved for this task.</p>;
  return (
    <>
      <label className="field inline">
        <span>Seed</span>
        <select value={run?.id ?? ""} onChange={(e) => setSeedRun(e.target.value)}>
          {runs.map((r) => (
            <option key={r.id} value={r.id}>
              Seed {r.seed}
            </option>
          ))}
        </select>
      </label>
      {run && (
        <ArtifactView loaded={loaded} what={run.label}>
          {(d) => (
            <>
              <TrafficTable r={d.result} />
              <RoundCharts d={d} />
              <RoundTable d={d} bytes="tcp" />
            </>
          )}
        </ArtifactView>
      )}
    </>
  );
}

function Network({ task }: { task: TaskId }) {
  const summary = useArtifact(NETWORK_SUMMARY_PATH, parseNetworkSummary);
  return (
    <Card
      id="network"
      title="Networked FedAvg and communication"
      subtitle="A separate validation study: Flower clients and server exchanging updates over localhost gRPC. Plaintext runs only; TLS evidence is under Privacy."
      badge={<Badge kind="saved" />}
    >
      <Notice kind="info" title="Two different byte measurements.">
        The sequential simulation records <strong>uploaded model array bytes before serialization</strong>. The network study records{" "}
        <strong>measured TCP payload bytes</strong>, which include HTTP/2 and gRPC framing. They are not comparable. Per-hospital traffic is shown only
        where a run file records it, never split out of a total.
      </Notice>
      <ArtifactView loaded={summary} what="The networked FedAvg summary">
        {(s) => (
          <>
            <KeyValues
              items={[
                ["Transport", s.transport ?? "Localhost gRPC (not recorded in summary)"],
                ["Recorded seeds", s.seeds.join(", ") || "none"],
                ["Rounds per run", s.rounds === null ? <span className="na">Not recorded</span> : String(s.rounds)],
                ["Evaluation split", "Validation only; the test split is not used in this study"],
              ]}
            />
            <NetworkTable s={s} task={task} />
            <h4>Round history by seed</h4>
            <NetworkSeedHistory task={task} />
          </>
        )}
      </ArtifactView>
      <Sources paths={[NETWORK_SUMMARY_PATH]} note="Per-seed run files are discovered at staging time." />
    </Card>
  );
}

// ---- Privacy and limitations ------------------------------------------------------

function TlsEvidence() {
  const summary = useArtifact(TLS_SUMMARY_PATH, parseNetworkSummary);
  const result = useArtifact(TLS_RESULT_PATH, parseRunResult);
  const yesNo = (v: boolean | null) => (v === null ? <span className="na">Not recorded</span> : v ? "Yes" : "No");
  return (
    <Card
      title="Transport check: server-authenticated TLS"
      subtitle="Diabetes full, seed 42, localhost. Evidence that the transport was encrypted and the server authenticated, for this run only."
      badge={<Badge kind="saved" />}
      level={3}
    >
      <ArtifactView loaded={result} what="TLS run result">
        {(r) =>
          r.tls === null ? (
            <Notice kind="warn" title="No TLS fields.">The run record has no tls_validation section, so no TLS claim is shown.</Notice>
          ) : (
            <>
              <KeyValues
                items={[
                  ["Transport security", r.transport ?? <span className="na">Not recorded</span>],
                  ["TLS version", r.tls.version ?? <span className="na">Not recorded</span>],
                  ["Verified server identity", r.tls.server_identity ?? <span className="na">Not recorded</span>],
                  ["Untrusted certificate rejected", yesNo(r.tls.untrusted_rejected)],
                  ["Task", r.task === null ? <span className="na">Not recorded</span> : r.task in TASKS ? TASKS[r.task as TaskId].label : r.task],
                  ["Seed", r.seed ?? <span className="na">Not recorded</span>],
                  ["Rounds", r.configured_rounds ?? <span className="na">Not recorded</span>],
                  ["Final validation ROC-AUC", <Val v={r.validation?.roc_auc} digits={4} />],
                ]}
              />
              <TrafficTable r={r} />
            </>
          )
        }
      </ArtifactView>
      <ArtifactView loaded={summary} what="TLS evidence summary">
        {(s) => (
          <p className="small muted">
            The TLS summary records seed{s.seeds.length === 1 ? "" : "s"} {s.seeds.join(", ") || "none"} for {Object.keys(s.tasks).map((k) => (k in TASKS ? TASKS[k as TaskId].label : k)).join(", ") || "no task"}.
          </p>
        )}
      </ArtifactView>
      <p className="small muted">
        TLS-run traffic is kept out of the plaintext network table because encryption changes the byte counts. TLS protects updates in transit; it does
        not hide them from the server.
      </p>
      <Sources paths={[TLS_SUMMARY_PATH, TLS_RESULT_PATH]} />
    </Card>
  );
}

function Privacy() {
  return (
    <section id="privacy" className="card" aria-labelledby="privacy-title">
      <header className="card-head">
        <h2 id="privacy-title">Privacy and limitations</h2>
      </header>
      <div className="grid two">
        <div>
          <h3>What the experiment does</h3>
          <ul>
            <li>Each simulated hospital trains on its own training rows. Raw rows stay at the client during the federated run.</li>
            <li>Each hospital sends its individual model update to the server. The server can see every individual update.</li>
            <li>Shared preprocessing (scaling) was fitted centrally on the simulated training data before allocation.</li>
            <li>The centralized models are a separate research benchmark trained on pooled data.</li>
          </ul>
        </div>
        <div>
          <h3>Not implemented or evaluated</h3>
          <ul>
            <li>Differential privacy: not implemented.</li>
            <li>Secure aggregation: not implemented.</li>
            <li>Gradient-reconstruction and membership-inference attacks: not evaluated.</li>
            <li>No privacy score or guarantee is claimed. Federated learning alone does not guarantee privacy.</li>
            <li>No real hospital deployment and no clinical performance claim. Hospitals A–C are simulated partitions of public data.</li>
            <li>Results are single-seed unless a seed list is shown.</li>
          </ul>
        </div>
      </div>
      <TlsEvidence />
    </section>
  );
}

function Provenance({ task }: { task: TaskId }) {
  const t = TASKS[task];
  return (
    <Card id="provenance" title="Data and provenance">
      <div className="grid two">
        <KeyValues
          items={[
            ["Dataset", t.dataset],
            ["Source version", t.versionNote],
            ["Representation", t.representation ?? `${t.features} predictors`],
            ["Class 0", t.classLabels[0]],
            ["Class 1", t.classLabels[1]],
            ["Label definition", t.labelNote],
            ["Splits", "Revised v1: group-disjoint train / validation / test (≈64/16/20), seed 42; zero shared feature vectors across splits"],
            ["Preprocessing", "Shared scaling fitted on the training split only, then applied unchanged to validation and test"],
            ["Hospital allocation", "Dirichlet non-IID (α = 0.5, seed 42) over training rows only"],
          ]}
        />
        <div className="small">
          <p>
            Grouping identical feature vectors across splits does not establish patient identity, and results on simulated hospitals do not show
            generalization to real hospitals.
          </p>
          {t.disease === "diabetes" && (
            <p>
              Diabetes full and reduced use the same records, split membership and hospital allocation. Reduced drops GenHlth, PhysHlth and DiffWalk; its
              metrics are loaded from separate result files.
            </p>
          )}
          <p>
            Interpretation follows <code>docs/experiment-protocol.md</code>, <code>docs/dataset-sources.md</code> and <code>docs/project-status.md</code>.
          </p>
        </div>
      </div>
      <Sources paths={[PARTITION_PATH, t.baselinePath, t.fnnPath, matchedPath(task)]} />
    </Card>
  );
}

function AtAGlance({ task }: { task: TaskId }) {
  const t = TASKS[task];
  const lr = useArtifact(t.baselinePath, parseBaseline);
  const fnn = useArtifact(t.fnnPath, parseFnn);
  const v = (x: number | null | undefined) => (x === null || x === undefined ? null : x.toFixed(3));
  const L = lr?.status === "ok" ? lr.data.test : null;
  const F = fnn?.status === "ok" ? fnn.data.test : null;
  return (
    <section className="stats-strip four" aria-label="Centralized baselines at a glance">
      <StatTile icon="▲" label="Logistic Regression ROC-AUC" value={v(L?.roc_auc)} sub="Centralized · held-out test" tone="teal" />
      <StatTile icon="◎" label="Logistic Regression recall" value={v(L?.recall)} sub="Threshold 0.5 · held-out test" />
      <StatTile icon="▲" label="Centralized FNN ROC-AUC" value={v(F?.roc_auc)} sub="Standalone run · held-out test" tone="teal" />
      <StatTile icon="◎" label="Centralized FNN recall" value={v(F?.recall)} sub="Threshold 0.5 · held-out test" />
    </section>
  );
}

export function Results() {
  const { task, section, href } = useApp();
  useEffect(() => {
    if (section) document.getElementById(section)?.scrollIntoView({ block: "start" });
  }, [section]);
  return (
    <>
      <PageHead eyebrow="Saved research artifacts" title="Results & Reports" lead={<>Task: <strong>{TASKS[task].label}</strong>. Every number on this page is read from a saved result file.</>} />
      <nav className="subnav" aria-label="Results sections">
        {SECTIONS.map((s) => (
          <a key={s.id} href={href("results", { section: s.id })}>
            {s.label}
          </a>
        ))}
      </nav>
      <AtAGlance key={`g-${task}`} task={task} />
      <History />
      <section id="evaluation" className="section" aria-labelledby="evaluation-title">
        <h2 id="evaluation-title">Model evaluation</h2>
        <MatchedComparison key={`m-${task}`} task={task} />
        <Baselines key={`b-${task}`} task={task} />
      </section>
      <Preliminary />
      <Network key={`n-${task}`} task={task} />
      <Privacy />
      <Provenance task={task} />
    </>
  );
}
