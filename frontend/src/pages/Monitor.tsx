import { useEffect, useMemo, useState } from "react";
import { FlowDiagram } from "../components/FlowDiagram";
import { bytesLabel, RoundCharts, roundBytes, RunSummary, selectedRound, useRun, type RunData } from "../components/run";
import { PageHead } from "../components/Shell";
import { ArtifactView, Badge, Card, KeyValues, Notice, Segmented, Sources, Val } from "../components/ui";
import { useManifest } from "../lib/artifacts";
import { fmtBytes, fmtInt } from "../lib/format";
import { HOSPITALS, type Hospital } from "../lib/parse";
import { listRuns, pickRun, runAvailable, type RunDef } from "../lib/runs";
import { useApp, type ExperimentConfig } from "../lib/state";
import { TASKS } from "../lib/tasks";

// ---- Prototype preview -------------------------------------------------------

type Phase = "sent" | "training" | "received" | "aggregate";
export interface Step {
  round: number;
  phase: Phase;
  hospital?: Hospital;
}

export function buildSteps(c: ExperimentConfig): Step[] {
  const steps: Step[] = [];
  for (let r = 1; r <= c.rounds; r++) {
    steps.push({ round: r, phase: "sent" }, { round: r, phase: "training" });
    for (const h of c.hospitals) steps.push({ round: r, phase: "received", hospital: h });
    steps.push({ round: r, phase: "aggregate" });
  }
  return steps;
}

const PHASE_TEXT: Record<Phase, string> = {
  sent: "Global model sent",
  training: "Local training",
  received: "Update received",
  aggregate: "Server aggregation",
};

function describe(s: Step, c: ExperimentConfig): string {
  const who = c.hospitals.map((h) => `Hospital ${h}`).join(", ");
  switch (s.phase) {
    case "sent":
      return `Round ${s.round}: server sends the current global model to ${who}.`;
    case "training":
      return `Round ${s.round}: each hospital trains on its own rows for ${c.localEpochs} local epoch${c.localEpochs > 1 ? "s" : ""}.`;
    case "received":
      return `Round ${s.round}: update received from Hospital ${s.hospital}.`;
    case "aggregate":
      return `Round ${s.round}: server averages ${c.hospitals.length} updates, weighted by sample count, into a new global model.`;
  }
}

type ClientState = "idle" | "model received" | "training" | "update sent" | "no update";

function clientStates(steps: Step[], index: number, c: ExperimentConfig, interrupted: Hospital | null): Record<Hospital, ClientState> {
  const out = { A: "idle", B: "idle", C: "idle" } as Record<Hospital, ClientState>;
  if (index < 0) return out;
  const cur = steps[index];
  const roundSteps = steps.slice(0, index + 1).filter((s) => s.round === cur.round);
  for (const h of c.hospitals) {
    if (cur.phase === "aggregate") out[h] = "update sent";
    else if (roundSteps.some((s) => s.phase === "received" && s.hospital === h)) out[h] = "update sent";
    else if (roundSteps.some((s) => s.phase === "training")) out[h] = "training";
    else out[h] = "model received";
  }
  if (interrupted) out[interrupted] = "no update";
  return out;
}

function Preview() {
  const { config, task, href } = useApp();
  // The global task selector always wins, so the preview never shows a stale task.
  const c: ExperimentConfig = config ? { ...config, task } : { task, hospitals: [...HOSPITALS], rounds: 3, localEpochs: 1 };
  const key = `${c.hospitals.join("")}-${c.rounds}`;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const steps = useMemo(() => buildSteps(c), [key, c.localEpochs]);
  const [index, setIndex] = useState(-1);
  const [playing, setPlaying] = useState(false);
  const [withInterruption, setWithInterruption] = useState(false);
  const [retried, setRetried] = useState(false);
  const dropRound = Math.min(2, c.rounds);
  const dropHospital = c.hospitals[c.hospitals.length - 1];

  const next = steps[index + 1];
  const blocked = withInterruption && !retried && next?.phase === "received" && next.round === dropRound && next.hospital === dropHospital;
  const interrupted = blocked && index >= 0 && steps[index].round === dropRound;
  const done = index >= steps.length - 1;

  useEffect(() => {
    if (!playing || done || blocked) {
      if (playing && (done || blocked)) setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => setIndex((i) => i + 1), 900);
    return () => window.clearTimeout(id);
  }, [playing, index, done, blocked]);

  const reset = () => {
    setIndex(-1);
    setPlaying(false);
    setRetried(false);
  };
  const retry = () => {
    // Rewind to the start of the interrupted round; the retry succeeds.
    setIndex(steps.findIndex((s) => s.round === dropRound) - 1);
    setRetried(true);
  };

  const cur = index >= 0 ? steps[index] : null;
  const states = clientStates(steps, index, c, interrupted ? dropHospital : null);
  const log = steps.slice(0, index + 1).map((s) => describe(s, c));
  const receivedFrom = cur
    ? steps.slice(0, index + 1).filter((s) => s.round === cur.round && s.phase === "received" && s.hospital).map((s) => s.hospital as Hospital)
    : [];

  return (
    <>
      <Notice kind="info" title="Prototype preview.">
        A simulated walkthrough of the federated workflow using your setup choices. It starts no training job, contacts no hospital, and
        produces no metrics. For recorded rounds, switch to Replay saved run.
      </Notice>
      <Card
        title="Live view"
        subtitle={cur ? `Round ${cur.round}: ${PHASE_TEXT[cur.phase].toLowerCase()}${cur.hospital ? ` (Hospital ${cur.hospital})` : ""}` : "Press Next step or Auto-play to start"}
        badge={<Badge kind="preview" />}
        className="live-card"
      >
        <FlowDiagram
          phase={cur ? cur.phase : "idle"}
          active={c.hospitals}
          receivedFrom={receivedFrom}
          blocked={interrupted ? dropHospital : null}
          caption={false}
        />
      </Card>
      <div className="grid two">
        <Card title="Preview configuration" badge={<Badge kind="preview" />}>
          <KeyValues
            items={[
              ["Task", TASKS[c.task].label],
              ["Hospitals", c.hospitals.join(", ")],
              ["Rounds", c.rounds],
              ["Local epochs", c.localEpochs],
            ]}
          />
          {!config && <p className="small muted">Default preview settings. Set your own in Experiment Setup.</p>}
          <a className="btn small" href={href("setup")}>
            ✎ Edit setup
          </a>
          <label className="check scenario">
            <input
              type="checkbox"
              checked={withInterruption}
              onChange={(e) => {
                setWithInterruption(e.target.checked);
                reset();
              }}
            />
            Include sample interrupted round (Hospital {dropHospital} misses round {dropRound})
          </label>
        </Card>

        <Card
          title="Round progress"
          badge={<Badge kind="preview" />}
          subtitle={cur ? `Round ${cur.round} of ${c.rounds} · step ${index + 1} of ${steps.length}` : `Ready · ${steps.length} steps over ${c.rounds} rounds`}
        >
          <ol className="phases" aria-label="Round phases">
            {(["sent", "training", "received", "aggregate"] as Phase[]).map((p) => {
              const state = !cur ? "todo" : cur.phase === p ? (interrupted && p === "received" ? "blocked" : "now") : ["sent", "training", "received", "aggregate"].indexOf(p) < ["sent", "training", "received", "aggregate"].indexOf(cur.phase) ? "done" : "todo";
              return (
                <li key={p} className={`phase phase-${state}`}>
                  <span aria-hidden="true">{state === "done" ? "✓" : state === "now" ? "●" : state === "blocked" ? "!" : "○"}</span> {PHASE_TEXT[p]}
                  <span className="sr-only"> ({state})</span>
                </li>
              );
            })}
          </ol>
          <div className="clients-status">
            {c.hospitals.map((h) => (
              <div key={h} className={`client-chip state-${states[h].replace(" ", "-")}`}>
                <strong>Hospital {h}</strong>
                <span>{states[h]}</span>
              </div>
            ))}
          </div>
          {interrupted ? (
            <Notice kind="warn" title={`Round ${dropRound} interrupted (sample scenario).`}>
              No update arrived from Hospital {dropHospital} before the round deadline. In this preview the server does not aggregate a partial
              round. Retry the round, or reset the preview.
              <div className="form-actions">
                <button className="btn primary small" onClick={retry}>
                  ↻ Retry round {dropRound}
                </button>
                <button className="btn small" onClick={reset}>
                  Reset preview
                </button>
              </div>
            </Notice>
          ) : (
            <div className="form-actions">
              <button className="btn primary" onClick={() => setIndex((i) => i + 1)} disabled={done}>
                Next step →
              </button>
              <button className="btn" onClick={() => setPlaying((p) => !p)} disabled={done} aria-pressed={playing}>
                {playing ? "❚❚ Pause" : "▶ Auto-play"}
              </button>
              <button className="btn" onClick={reset} disabled={index < 0}>
                Reset
              </button>
            </div>
          )}
          {done && <p className="small">✓ Preview complete. No artifact was written.</p>}
        </Card>
      </div>
      <Card title="Event log" badge={<Badge kind="preview" />} level={2}>
        <ol className="log" aria-live="polite">
          {log.length === 0 ? <li className="muted">No steps yet. Press Next step.</li> : log.map((l, i) => <li key={i}>{l}</li>)}
          {interrupted && <li className="log-warn">Round {dropRound}: no update from Hospital {dropHospital}. Round paused.</li>}
        </ol>
      </Card>
    </>
  );
}

// ---- Saved replay ------------------------------------------------------------

function ReplayRun({ run, d }: { run: RunDef; d: RunData }) {
  const { href } = useApp();
  const first = d.rounds[0]?.round ?? null;
  const [active, setActive] = useState<number | null>(selectedRound(d) ?? first);
  const idx = d.rounds.findIndex((r) => r.round === active);
  const round = d.rounds[idx];
  if (d.rounds.length === 0) return <Notice>This run has no recorded rounds.</Notice>;
  const bytes = roundBytes(round, run.bytes);
  return (
    <>
      <Card
        title={`Round ${round.round} of ${d.rounds.length} recorded`}
        badge={<Badge kind="saved">Saved history</Badge>}
        subtitle="Replay shows what the run recorded: participants, client sample counts, bytes and validation metrics."
      >
        <div className="round-nav">
          <button className="btn small" onClick={() => setActive(d.rounds[idx - 1].round)} disabled={idx <= 0}>
            ← Previous
          </button>
          <label className="slider">
            <span className="sr-only">Recorded round</span>
            <input
              type="range"
              min={0}
              max={d.rounds.length - 1}
              value={idx}
              onChange={(e) => setActive(d.rounds[Number(e.target.value)].round)}
              aria-valuetext={`Round ${round.round}`}
            />
          </label>
          <button className="btn small" onClick={() => setActive(d.rounds[idx + 1].round)} disabled={idx >= d.rounds.length - 1}>
            Next →
          </button>
        </div>
        <div className="grid two">
          <div>
            <h3>Participants</h3>
            <div className="clients-status">
              {HOSPITALS.map((h) => {
                const c = round.clients.find((x) => x.hospital === h);
                return (
                  <div key={h} className={`client-chip ${c ? "state-update-sent" : "state-idle"}`}>
                    <strong>Hospital {h}</strong>
                    <span>{c ? `participated · ${c.samples === null ? "samples n/a" : `${fmtInt(c.samples)} samples`}` : "not recorded in this round"}</span>
                  </div>
                );
              })}
            </div>
            <p className="small">
              {bytesLabel(run.bytes)}, all clients: {bytes === null ? <span className="na">Not recorded for every client</span> : <strong>{fmtBytes(bytes)}</strong>}
            </p>
          </div>
          <div>
            <h3>Validation metrics after round {round.round}</h3>
            <KeyValues
              items={[
                ["Loss (binary cross-entropy)", <Val v={round.validation?.binary_crossentropy} />],
                ["ROC-AUC", <Val v={round.validation?.roc_auc} />],
                ["Average precision", <Val v={round.validation?.average_precision} />],
                ["Precision", <Val v={round.validation?.precision} />],
                ["Recall", <Val v={round.validation?.recall} />],
                ["F1", <Val v={round.validation?.f1} />],
              ]}
            />
            <p className="small muted">Threshold {d.result.threshold ?? "unrecorded"} · validation split.</p>
          </div>
        </div>
        <RoundCharts d={d} active={round.round} onSelect={setActive} />
        <p className="small muted">Click a point on either chart to jump to that round. Dispatch and local-training timings are not recorded, so replay does not show them.</p>
        <div className="form-actions">
          <a className="btn primary" href={href("results", { run: run.id, section: "history" })}>
            Open in Results &amp; Reports →
          </a>
        </div>
      </Card>
      <Card title="Run summary" badge={<Badge kind="saved" />}>
        <RunSummary run={run} d={d} />
        <Sources paths={[run.resultPath, run.roundsPath, ...(run.selectionPath ? [run.selectionPath] : [])]} />
      </Card>
    </>
  );
}

function Replay() {
  const { task, runId, set } = useApp();
  const manifest = useManifest();
  const m = manifest.status === "ok" ? manifest.data : null;
  const runs = listRuns(task, m);
  const run = pickRun(task, runId, m);
  const loaded = useRun(run);
  return (
    <>
      <div className="toolbar">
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
      </div>
      {run && (
        <ArtifactView loaded={loaded} what={run.label}>
          {(d) => <ReplayRun key={run.id} run={run} d={d} />}
        </ArtifactView>
      )}
    </>
  );
}

export function Monitor() {
  const { mode, set, task } = useApp();
  return (
    <>
      <PageHead
        eyebrow="Coordinator workspace"
        title="Training Monitor"
        lead={
          <>
            Task: <strong>{TASKS[task].label}</strong>
          </>
        }
      />
      <div className="toolbar">
        <Segmented
          label="Monitor mode"
          value={mode}
          onChange={(v) => set({ mode: v })}
          options={[
            { value: "preview", label: "◇ Prototype preview" },
            { value: "replay", label: "■ Replay saved run" },
          ]}
        />
      </div>
      {mode === "preview" ? <Preview /> : <Replay />}
    </>
  );
}
