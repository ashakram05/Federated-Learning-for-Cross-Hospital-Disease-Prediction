import { ClassBar, ClassLegend } from "../components/charts";
import { useRun } from "../components/run";
import { PageHead } from "../components/Shell";
import { ArtifactView, Badge, Card, Sources, StatTile } from "../components/ui";
import { useArtifact, useManifest } from "../lib/artifacts";
import { fmtInt, fmtPct } from "../lib/format";
import { parsePartitionSummary } from "../lib/parse";
import { KIND_LABEL, listRuns, pickRun, runAvailable, type RunDef } from "../lib/runs";
import { useApp } from "../lib/state";
import { PARTITION_PATH, TASKS } from "../lib/tasks";

function RunRow({ run }: { run: RunDef }) {
  const { href } = useApp();
  const manifest = useManifest();
  const available = runAvailable(run, manifest.status === "ok" ? manifest.data : null);
  const loaded = useRun(available ? run : null);
  let detail: React.ReactNode = <Badge kind="unavailable" />;
  if (available && loaded?.status === "loading") detail = <span className="muted">Loading…</span>;
  if (loaded?.status === "invalid") detail = <Badge kind="warning">Artifact problem</Badge>;
  if (loaded?.status === "ok") {
    const hospitals = new Set(loaded.data.rounds.flatMap((r) => r.clients.map((c) => c.hospital)));
    detail = (
      <span>
        {loaded.data.rounds.length} recorded rounds · Hospitals {[...hospitals].sort().join(", ") || "none recorded"}
      </span>
    );
  }
  return (
    <li className="run-row">
      <div>
        <strong>{run.label}</strong>
        <div className="small muted">
          {KIND_LABEL[run.kind]} · {run.note}
        </div>
        <div className="small">{detail}</div>
      </div>
      <div className="run-actions">
        {available && loaded?.status === "ok" ? (
          <>
            <a className="btn small" href={href("monitor", { mode: "replay", run: run.id })}>
              Replay
            </a>
            <a className="btn small" href={href("results", { run: run.id, section: "history" })}>
              Results
            </a>
          </>
        ) : (
          <span className="small muted">No saved record</span>
        )}
      </div>
    </li>
  );
}

function CoordinatorStats() {
  const { task } = useApp();
  const t = TASKS[task];
  const manifest = useManifest();
  const m = manifest.status === "ok" ? manifest.data : null;
  const summary = useArtifact(PARTITION_PATH, parsePartitionSummary);
  const p = summary?.status === "ok" ? summary.data[t.disease] : undefined;
  const total = p ? p.clients.reduce((a, c) => a + c.sample_count, 0) : null;
  // Most skewed client: the smallest minority-class share.
  const skew = p
    ? p.clients
        .map((c) => ({ h: c.hospital, n: Math.min(c.class_counts[0], c.class_counts[1]), total: c.sample_count }))
        .sort((a, b) => a.n / a.total - b.n / b.total)[0]
    : null;
  const runs = listRuns(task, m).filter((r) => runAvailable(r, m)).length;
  return (
    <section className="stats-strip four" aria-label={`${t.label} at a glance (saved experiments)`}>
      <StatTile icon="✚" label="Participating hospitals" value={p ? String(p.clients.length) : null} sub={`Dirichlet α = ${p?.alpha ?? "?"}, seed ${p?.seed ?? "?"}`} tone="teal" />
      <StatTile icon="▦" label="Training rows" value={total === null ? null : fmtInt(total)} sub="Training split only" />
      <StatTile
        icon="!"
        label="Most skewed hospital"
        value={skew ? `Hospital ${skew.h}` : null}
        sub={skew ? `Minority class is ${fmtPct(skew.n, skew.total)} of its rows` : undefined}
        tone="warn"
      />
      <StatTile icon="↻" label="Saved FedAvg runs" value={String(runs)} sub={runs ? "Ready to replay" : "None saved for this task"} />
    </section>
  );
}

export function Coordinator() {
  const { task, href } = useApp();
  const t = TASKS[task];
  const manifest = useManifest();
  const m = manifest.status === "ok" ? manifest.data : null;
  const summary = useArtifact(PARTITION_PATH, parsePartitionSummary);
  const runs = listRuns(task, m);
  const replay = pickRun(task, null, m);

  return (
    <>
      <PageHead
        eyebrow="Coordinator workspace"
        title="Coordinator Console"
        lead={
          <>
            Task in scope: <strong>{t.label}</strong> ({t.features} features).
          </>
        }
        actions={
          <>
            <a className="btn primary" href={href("setup")}>
              ＋ New Experiment
            </a>
            <a className="btn" href={href("monitor", { mode: "replay", run: replay?.id ?? null })}>
              ↻ Replay Saved Run
            </a>
          </>
        }
      />

      <CoordinatorStats />

      <Card
        title="Simulated hospitals"
        subtitle="Training rows allocated to each client. Validation and test rows are never allocated."
        badge={<Badge kind="saved" />}
      >
        <ArtifactView loaded={summary} what="Hospital partition summary">
          {(s) => {
            const p = s[t.disease];
            if (!p) return <p className="na">No partition recorded for {t.disease}.</p>;
            return (
              <>
                <ClassLegend classNames={t.classLabels} />
                <div className="grid three">
                  {p.clients.map((c) => (
                    <div key={c.hospital} className="hospital-tile">
                      <ClassBar counts={c.class_counts} label={`Hospital ${c.hospital}`} classNames={t.classLabels} />
                      <div className="preview-inline">
                        <Badge kind="preview">Preview: ready for next round</Badge>
                      </div>
                    </div>
                  ))}
                </div>
                <p className="small muted">
                  Dirichlet α = {p.alpha ?? "unrecorded"} · seed {p.seed ?? "unrecorded"} · {fmtInt(p.clients.reduce((a, c) => a + c.sample_count, 0))} training rows
                  in total. {t.disease === "diabetes" && "Both diabetes representations share this allocation."} Readiness labels are a
                  prototype preview; no client connection is recorded.
                </p>
              </>
            );
          }}
        </ArtifactView>
        <Sources paths={[PARTITION_PATH]} />
      </Card>

      <Card title="Saved experiments" subtitle={`Runs recorded for ${t.label.toLowerCase()}`} badge={<Badge kind="saved" />}>
        <ul className="run-list">
          {runs.map((r) => (
            <RunRow key={r.id} run={r} />
          ))}
        </ul>
        {runs.every((r) => !runAvailable(r, m)) && (
          <p className="small muted">
            No federated run has been saved for this task yet. Centralized baselines are available in{" "}
            <a href={href("results", { section: "evaluation" })}>Results &amp; Reports</a>.
          </p>
        )}
      </Card>
    </>
  );
}
