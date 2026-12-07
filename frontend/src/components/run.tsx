import type React from "react";
import { useArtifact, type Loaded } from "../lib/artifacts";
import { fmtBytes, fmtInt } from "../lib/format";
import { parseRounds, parseRunResult, parseSelection, type Round, type RunResult, type Selection } from "../lib/parse";
import { KIND_LABEL, type RunDef } from "../lib/runs";
import { TASKS } from "../lib/tasks";
import { LineChart } from "./charts";
import { Badge, KeyValues, Notice, Val } from "./ui";

export interface RunData {
  result: RunResult;
  rounds: Round[];
  selection: Selection | null;
}

/** Load a run's result, rounds and optional selection, and cross-check them. */
export function useRun(run: RunDef | null): Loaded<RunData> | null {
  const result = useArtifact(run?.resultPath ?? null, parseRunResult);
  const rounds = useArtifact(run?.roundsPath ?? null, parseRounds);
  const selection = useArtifact(run?.selectionPath ?? null, parseSelection);
  if (!run || !result) return null;
  if (result.status !== "ok") return result;
  if (!rounds || rounds.status === "loading") return { status: "loading", path: run.roundsPath };
  // A run with no separate rounds file may still carry its history.
  const roundList = rounds.status === "ok" ? rounds.data : result.data.history;
  if (!roundList) return rounds.status === "invalid" ? rounds : { status: "missing", path: run.roundsPath };
  if (rounds.status === "ok" && result.data.history && JSON.stringify(result.data.history) !== JSON.stringify(rounds.data)) {
    return { status: "invalid", path: run.roundsPath, error: "the round file does not match the history in the run record, so neither is shown" };
  }
  if (result.data.task && result.data.task !== run.task) {
    return { status: "invalid", path: run.resultPath, error: `run records task "${result.data.task}" but was listed under "${run.task}"` };
  }
  if (selection?.status === "loading") return { status: "loading", path: run.selectionPath ?? run.resultPath };
  const selRound = selection?.status === "ok" ? selection.data.selected_round : null;
  if (selRound !== null && result.data.selected_round !== null && selRound !== result.data.selected_round) {
    return {
      status: "invalid",
      path: run.selectionPath ?? run.resultPath,
      error: `the selection file records round ${selRound} but the run record says round ${result.data.selected_round}, so neither is shown`,
    };
  }
  return {
    status: "ok",
    path: run.resultPath,
    data: { result: result.data, rounds: roundList, selection: selection?.status === "ok" ? selection.data : null },
  };
}

export function selectedRound(d: RunData): number | null {
  return d.selection?.selected_round ?? d.result.selected_round;
}
export function selectionCriterion(d: RunData): string | null {
  return d.selection?.criterion ?? d.result.selection;
}

const hospitalsOf = (r: Round) => r.clients.map((c) => c.hospital).join(", ");

/** Total recorded bytes for a round, only when every participating client recorded a value. */
export function roundBytes(r: Round, kind: "array" | "tcp"): number | null {
  const vals = r.clients.map((c) => (kind === "array" ? c.payload_bytes : c.tcp_payload_bytes));
  if (vals.length === 0 || vals.some((v) => v === null)) return null;
  return (vals as number[]).reduce((a, b) => a + b, 0);
}

export function bytesLabel(kind: "array" | "tcp") {
  return kind === "array" ? "Uploaded model array bytes (before serialization)" : "Measured TCP payload bytes (includes HTTP/2 and gRPC framing)";
}

export function RunSummary({ run, d }: { run: RunDef; d: RunData }) {
  const r = d.result;
  const completed = r.completed_rounds ?? d.rounds.length;
  const participants = new Set(d.rounds.flatMap((x) => x.clients.map((c) => c.hospital)));
  const sel = selectedRound(d);
  return (
    <>
      <div className="badge-row">
        <Badge kind="saved" />
        {run.kind === "preliminary" && <Badge kind="prelim" />}
        {r.status === "Completed" && <Badge kind="ok" />}
        {r.status !== null && r.status !== "Completed" && <Badge kind="warning">Status: {r.status}</Badge>}
      </div>
      <KeyValues
        items={[
          ["Run type", KIND_LABEL[run.kind]],
          ["Task", TASKS[run.task].label],
          ["Algorithm", "Flower FedAvg, weighted by client sample count"],
          ["Seed", r.seed ?? <span className="na">Unavailable</span>],
          ["Rounds (configured / completed)", <>{r.configured_rounds ?? "—"} / {completed}</>],
          ["Participating clients", participants.size ? `${participants.size} (Hospitals ${[...participants].sort().join(", ")})` : "None recorded"],
          ["Local epochs per round", r.local_epochs ?? <span className="na">Unavailable</span>],
          ["Batch size", r.batch_size ?? <span className="na">Unavailable</span>],
          ["Optimizer state", r.optimizer_state ?? <span className="na">Unavailable</span>],
          ["Decision threshold (round history)", <Val v={r.threshold} digits={2} />],
          ...(run.kind === "matched" && d.selection
            ? ([
                [
                  "Threshold used in the held-out comparison",
                  d.selection.comparison_threshold === null ? <span className="na">Not recorded</span> : <Val v={d.selection.comparison_threshold} digits={4} />,
                ],
                ...(d.selection.threshold_rule ? [["Threshold rule", d.selection.threshold_rule]] : []),
              ] as [string, React.ReactNode][])
            : []),
          ["Evaluation split", r.test_evaluated ? "Validation per round; test evaluated" : `Validation${r.validation_rows !== null ? ` (${fmtInt(r.validation_rows)} rows)` : ""}; test not evaluated`],
          ["Selected round", sel !== null ? `Round ${sel}` : <span className="na">Not recorded</span>],
          ["Selection criterion", selectionCriterion(d) ?? <span className="na">Not recorded</span>],
          ...(r.transport ? ([["Transport", r.transport]] as [string, string][]) : []),
          ...(r.elapsed_seconds !== null ? ([["Elapsed time", `${r.elapsed_seconds} s`]] as [string, string][]) : []),
        ]}
      />
      {r.traffic && r.traffic.length > 0 && <TrafficTable r={r} />}
      {r.limitations.length > 0 && (
        <div className="limits">
          <h4>Recorded limitations</h4>
          <ul>
            {r.limitations.map((l) => (
              <li key={l}>{l}</li>
            ))}
          </ul>
        </div>
      )}
    </>
  );
}

/** Network runs: measured TCP bytes per hospital, exactly as recorded. */
export function TrafficTable({ r }: { r: RunResult }) {
  if (!r.traffic) return null;
  return (
    <div className="table-wrap" tabIndex={0} role="region" aria-label="Measured traffic by hospital">
      <table>
        <caption>
          Measured traffic by hospital for the whole run. {r.measurement ?? "Measurement method not recorded."}
        </caption>
        <thead>
          <tr>
            <th scope="col">Hospital</th>
            <th scope="col" className="numcol">Training rows</th>
            <th scope="col" className="numcol">Upload bytes</th>
            <th scope="col" className="numcol">Download bytes</th>
          </tr>
        </thead>
        <tbody>
          {r.traffic.map((t) => (
            <tr key={t.hospital}>
              <th scope="row">Hospital {t.hospital}</th>
              <td className="numcol"><Val v={r.training_rows?.[t.hospital] ?? null} int /></td>
              <td className="numcol small">{t.upload === null ? <span className="na">Unavailable</span> : fmtBytes(t.upload)}</td>
              <td className="numcol small">{t.download === null ? <span className="na">Unavailable</span> : fmtBytes(t.download)}</td>
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <th scope="row">Recorded total, all directions</th>
            <td colSpan={3} className="numcol small">
              {r.total_tcp_payload_bytes === null ? <span className="na">Not recorded</span> : fmtBytes(r.total_tcp_payload_bytes)}
            </td>
          </tr>
        </tfoot>
      </table>
    </div>
  );
}

export function RoundCharts({ d, active, onSelect }: { d: RunData; active?: number | null; onSelect?: (round: number) => void }) {
  const sel = selectedRound(d);
  const series = (key: "binary_crossentropy" | "roc_auc") => d.rounds.map((r) => ({ x: r.round, y: r.validation?.[key] ?? null }));
  return (
    <div className="grid two">
      <LineChart
        title="Validation loss (binary cross-entropy) by round"
        xLabel="Round"
        yLabel="Validation loss"
        points={series("binary_crossentropy")}
        markX={sel}
        markLabel="selected"
        activeX={active}
        onSelectX={onSelect}
      />
      <LineChart
        title="Validation ROC-AUC by round"
        xLabel="Round"
        yLabel="ROC-AUC"
        points={series("roc_auc")}
        markX={sel}
        markLabel="selected"
        activeX={active}
        onSelectX={onSelect}
      />
    </div>
  );
}

export function RoundTable({ d, bytes, active }: { d: RunData; bytes: "array" | "tcp"; active?: number | null }) {
  if (d.rounds.length === 0) return <Notice>This run has no recorded rounds.</Notice>;
  const sel = selectedRound(d);
  // Network round files record no per-round bytes; their traffic is per run (see the traffic table).
  const showBytes = d.rounds.some((r) => roundBytes(r, bytes) !== null);
  return (
    <div className="table-wrap" tabIndex={0} role="region" aria-label="Round history table">
      <table>
        <caption>
          Saved round history. Validation metrics at threshold {d.result.threshold ?? "unrecorded"}.{" "}
          {showBytes ? `Bytes: ${bytesLabel(bytes).toLowerCase()}.` : "Per-round bytes are not recorded for this run."}
        </caption>
        <thead>
          <tr>
            <th scope="col">Round</th>
            <th scope="col">Participants</th>
            <th scope="col">Client samples</th>
            <th scope="col" className="numcol">Val. loss</th>
            <th scope="col" className="numcol">Val. ROC-AUC</th>
            <th scope="col" className="numcol">Val. recall</th>
            <th scope="col" className="numcol">Val. F1</th>
            {showBytes && <th scope="col" className="numcol">Round bytes, all clients</th>}
          </tr>
        </thead>
        <tbody>
          {d.rounds.map((r) => {
            const b = roundBytes(r, bytes);
            return (
              <tr key={r.round} className={r.round === active ? "row-active" : undefined}>
                <th scope="row">
                  {r.round}
                  {r.round === sel && <span className="tag">selected</span>}
                </th>
                <td>{hospitalsOf(r) || <span className="na">None recorded</span>}</td>
                <td className="small">
                  {r.clients.map((c) => (
                    <div key={c.hospital}>
                      {c.hospital}: {c.samples === null ? <span className="na">n/a</span> : fmtInt(c.samples)}
                    </div>
                  ))}
                </td>
                <td className="numcol"><Val v={r.validation?.binary_crossentropy} /></td>
                <td className="numcol"><Val v={r.validation?.roc_auc} /></td>
                <td className="numcol"><Val v={r.validation?.recall} /></td>
                <td className="numcol"><Val v={r.validation?.f1} /></td>
                {showBytes && <td className="numcol small">{b === null ? <span className="na">Not recorded for every client</span> : fmtBytes(b)}</td>}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
