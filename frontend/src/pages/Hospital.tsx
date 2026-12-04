import { useState } from "react";
import { ClassBar, ClassLegend } from "../components/charts";
import { useRun } from "../components/run";
import { PageHead } from "../components/Shell";
import { ArtifactView, Badge, Card, KeyValues, MetricsTable, Notice, Segmented, Sources, Val } from "../components/ui";
import { useArtifact, useManifest } from "../lib/artifacts";
import { fmtBytes, fmtInt, fmtPct } from "../lib/format";
import { HOSPITALS, parseLocalFnn, parseMatched, parsePartitionSummary, type Hospital } from "../lib/parse";
import { listRuns, runAvailable } from "../lib/runs";
import { useApp } from "../lib/state";
import { LOCAL_FNN_PATH, matchedPath, PARTITION_PATH, TASKS } from "../lib/tasks";

const READINESS = [
  { label: "Connected to coordinator", detail: "The hospital client is online and registered for this experiment." },
  { label: "Waiting for next round", detail: "No global model has arrived yet. Local data stays loaded and unchanged." },
  { label: "Global model received", detail: "The server's current model weights have arrived." },
  { label: "Training locally", detail: "The model trains on this hospital's own training rows." },
  { label: "Update sent", detail: "Only the updated model weights go back to the server. Rows stay here." },
];

function ReadinessPreview({ hospital }: { hospital: Hospital }) {
  const [i, setI] = useState(1);
  return (
    <Card title="Round readiness" subtitle="What waiting for the next round would look like from this hospital." badge={<Badge kind="preview" />}>
      <ol className="readiness">
        {READINESS.map((s, k) => (
          <li key={s.label} className={k < i ? "done" : k === i ? "now" : "todo"} aria-current={k === i ? "step" : undefined}>
            <span aria-hidden="true">{k < i ? "✓" : k === i ? "●" : "○"}</span>
            <div>
              <strong>{s.label}</strong>
              {k === i && <p className="small">{s.detail}</p>}
            </div>
          </li>
        ))}
      </ol>
      <div className="form-actions">
        <button className="btn small" onClick={() => setI((x) => (x + 1) % READINESS.length)}>
          Advance preview →
        </button>
        <button className="btn small" onClick={() => setI(1)}>
          Reset
        </button>
      </div>
      <p className="small muted">Hospital {hospital} preview. No connection exists and nothing here is recorded.</p>
    </Card>
  );
}

function Participation({ hospital }: { hospital: Hospital }) {
  const { task, runId, set, href } = useApp();
  const manifest = useManifest();
  const m = manifest.status === "ok" ? manifest.data : null;
  const runs = listRuns(task, m).filter((r) => runAvailable(r, m));
  const run = runs.find((r) => r.id === runId) ?? runs[0] ?? null;
  const loaded = useRun(run);
  return (
    <Card
      title="Training participation"
      subtitle="Recorded per round, from the clients listed in the selected saved run."
      badge={<Badge kind="saved" />}
    >
      {runs.length === 0 ? (
        <p className="na">No saved federated run for {TASKS[task].label.toLowerCase()}. Training status is unavailable.</p>
      ) : (
        <>
          <label className="field inline">
            <span>Saved run</span>
            <select value={run?.id ?? ""} onChange={(e) => set({ run: e.target.value })}>
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.label}
                </option>
              ))}
            </select>
          </label>
          {run && (
            <ArtifactView loaded={loaded} what={run.label}>
              {(d) => {
                const joined = d.rounds.filter((r) => r.clients.some((c) => c.hospital === hospital)).length;
                return (
                  <>
                    <p>
                      Hospital {hospital} participated in <strong>{joined}</strong> of {d.rounds.length} recorded rounds.
                    </p>
                    <div className="table-wrap" tabIndex={0} role="region" aria-label="Participation by round">
                      <table>
                        <caption>
                          Hospital {hospital} by round · {run.label}. Bytes: {run.bytes === "array" ? "uploaded model array bytes before serialization" : "measured TCP payload bytes"}.
                        </caption>
                        <thead>
                          <tr>
                            <th scope="col">Round</th>
                            <th scope="col">Participated</th>
                            <th scope="col" className="numcol">Samples</th>
                            <th scope="col" className="numcol">Local training loss</th>
                            <th scope="col" className="numcol">Bytes</th>
                          </tr>
                        </thead>
                        <tbody>
                          {d.rounds.map((r) => {
                            const c = r.clients.find((x) => x.hospital === hospital);
                            const b = c ? (run.bytes === "array" ? c.payload_bytes : c.tcp_payload_bytes) : null;
                            return (
                              <tr key={r.round}>
                                <th scope="row">{r.round}</th>
                                <td>{c ? "✓ Yes" : "— Not recorded"}</td>
                                <td className="numcol"><Val v={c?.samples} int /></td>
                                <td className="numcol"><Val v={c?.loss} /></td>
                                <td className="numcol small">{b === null ? <span className="na">Unavailable</span> : fmtBytes(b)}</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                    <a className="small" href={href("results", { run: run.id, section: "history" })}>
                      Open this run in Results &amp; Reports →
                    </a>
                  </>
                );
              }}
            </ArtifactView>
          )}
        </>
      )}
    </Card>
  );
}

function LocalModel({ hospital }: { hospital: Hospital }) {
  const { task } = useApp();
  const t = TASKS[task];
  const matched = useArtifact(matchedPath(task), parseMatched);
  const local = useArtifact(task === "cardiovascular" ? LOCAL_FNN_PATH : null, parseLocalFnn);
  return (
    <Card
      title={`Hospital ${hospital} local-only model`}
      subtitle="Trained only on this hospital's rows. Same matched comparison as Results & Reports."
      badge={<Badge kind="saved" />}
    >
      <ArtifactView loaded={matched} what="The matched held-out comparison">
        {(mt) => {
          if (mt.task && mt.task !== task) return <Notice kind="error">The matched result records task "{mt.task}", not "{task}". Comparison withheld.</Notice>;
          const model = mt.models[`hospital_${hospital}`];
          return (
            <>
              <MetricsTable
                caption={`Held-out test split${mt.test_rows !== null ? ` (${fmtInt(mt.test_rows)} rows)` : ""}, ${t.label}`}
                rows={[{ label: `Hospital ${hospital} only`, threshold: model?.threshold ?? null, metrics: model?.test ?? null }]}
              />
            </>
          );
        }}
      </ArtifactView>
      {local && (
        <ArtifactView loaded={local} what="Preliminary local-only results">
          {(l) => {
            const h = l.hospitals.find((x) => x.hospital === hospital);
            if (!h) return null;
            return (
              <div className="prelim-box">
                <Badge kind="prelim" />
                <MetricsTable
                  caption={`Earlier preliminary run: validation split (${l.validation_rows !== null ? fmtInt(l.validation_rows) : "?"} rows), ${l.epochs ?? "?"} epochs. Not the held-out test comparison.`}
                  rows={[{ label: `Hospital ${hospital} only`, threshold: l.threshold, metrics: h.validation }]}
                />
              </div>
            );
          }}
        </ArtifactView>
      )}
      <Sources paths={[matchedPath(task), ...(task === "cardiovascular" ? [LOCAL_FNN_PATH] : [])]} />
    </Card>
  );
}

export function HospitalPage() {
  const { task, hospital, set } = useApp();
  const t = TASKS[task];
  const summary = useArtifact(PARTITION_PATH, parsePartitionSummary);
  return (
    <>
      <PageHead
        eyebrow="Hospital workspace"
        title={`Hospital ${hospital}`}
        lead={
          <>
            Simulated client · <strong>{t.label}</strong>. Choosing a hospital filters this dashboard; it is not an access-control boundary.
          </>
        }
        actions={
          <Segmented
            label="Simulated hospital"
            value={hospital}
            onChange={(h) => set({ hospital: h })}
            options={HOSPITALS.map((h) => ({ value: h, label: `Hospital ${h}` }))}
          />
        }
      />
      <Notice kind="info">Aggregate counts and metrics only. There is no patient browser, record table, upload, individual prediction or diagnosis.</Notice>

      <ArtifactView loaded={summary} what="Hospital partition summary">
        {(s) => {
          const p = s[t.disease];
          if (!p) return <Notice kind="error">No {t.disease} partition recorded in the summary.</Notice>;
          const c = p.clients.find((x) => x.hospital === hospital);
          if (!c) return <Notice kind="error">Hospital {hospital} is not in the {t.disease} partition.</Notice>;
          const minority = Math.min(c.class_counts[0], c.class_counts[1]);
          const minorityClass = c.class_counts[0] <= c.class_counts[1] ? 0 : 1;
          return (
            <div className="grid two">
              <Card title="Local training data" badge={<Badge kind="saved" />} subtitle={p.status ?? undefined}>
                <div className="hero-number">
                  <span className="num">{fmtInt(c.sample_count)}</span>
                  <span>training rows at Hospital {hospital}</span>
                </div>
                <ClassBar counts={c.class_counts} label={`Hospital ${hospital} class balance`} emphasis classNames={t.classLabels} />
                <ClassLegend classNames={t.classLabels} />
                {minority / c.sample_count < 0.01 && (
                  <Notice kind="warn" title="Extreme imbalance.">
                    Class {minorityClass} is {fmtPct(minority, c.sample_count)} of this hospital's training rows ({fmtInt(minority)} rows), below 1%.
                  </Notice>
                )}
                <KeyValues
                  items={[
                    ["Allocation", "Dirichlet non-IID, per class"],
                    ["Alpha", p.alpha ?? <span className="na">Unavailable</span>],
                    ["Seed", p.seed ?? <span className="na">Unavailable</span>],
                    ["Rows allocated", "Training split only; validation and test rows are never allocated"],
                    ...(t.disease === "diabetes" ? ([["Representation", "Full and reduced share this allocation"]] as [string, string][]) : []),
                  ]}
                />
              </Card>
              <Card title="All hospitals" subtitle="Compare client class imbalance for this task." badge={<Badge kind="saved" />}>
                <div className="stack">
                  {p.clients.map((x) => (
                    <ClassBar key={x.hospital} counts={x.class_counts} label={`Hospital ${x.hospital}`} emphasis={x.hospital === hospital} classNames={t.classLabels} />
                  ))}
                </div>
                <div className="table-wrap">
                  <table>
                    <caption>Training rows by hospital and class</caption>
                    <thead>
                      <tr>
                        <th scope="col">Hospital</th>
                        <th scope="col" className="numcol">Rows</th>
                        <th scope="col" className="numcol">Class 0</th>
                        <th scope="col" className="numcol">Class 1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {p.clients.map((x) => (
                        <tr key={x.hospital} className={x.hospital === hospital ? "row-highlight" : undefined}>
                          <th scope="row">{x.hospital}</th>
                          <td className="numcol">{fmtInt(x.sample_count)}</td>
                          <td className="numcol">
                            {fmtInt(x.class_counts[0])} ({fmtPct(x.class_counts[0], x.sample_count)})
                          </td>
                          <td className="numcol">
                            {fmtInt(x.class_counts[1])} ({fmtPct(x.class_counts[1], x.sample_count)})
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <Sources paths={[PARTITION_PATH]} />
              </Card>
            </div>
          );
        }}
      </ArtifactView>

      <LocalModel hospital={hospital} />
      <Participation hospital={hospital} />
      <ReadinessPreview hospital={hospital} />
    </>
  );
}
