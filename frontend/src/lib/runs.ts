import type { Manifest } from "./artifacts";
import type { TaskId } from "./tasks";

export type RunKind = "matched" | "sequential" | "preliminary" | "network";

export interface RunDef {
  id: string;
  task: TaskId;
  kind: RunKind;
  label: string;
  resultPath: string;
  roundsPath: string;
  selectionPath: string | null;
  /** Which byte measurement the round history records. */
  bytes: "array" | "tcp";
  seed: number | null;
  note: string;
}

export const PRELIM_RUN_ID = "prelim-cardiovascular-2r";
const PRELIM_DIR = "revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/cardiovascular";
const TEN_ROUND_DIR = "revised_v1/fedavg/cardiovascular_10_rounds";

export const KIND_LABEL: Record<RunKind, string> = {
  matched: "Matched sequential FedAvg",
  sequential: "Sequential FedAvg",
  preliminary: "Preliminary demonstration",
  network: "Networked FedAvg (localhost gRPC)",
};

function fixedRuns(task: TaskId): RunDef[] {
  const runs: RunDef[] = [
    {
      id: `matched-${task}`,
      task,
      kind: "matched",
      label: "Matched FedAvg run (held-out comparison)",
      resultPath: `revised_v1/matched_fnn/${task}/fedavg/result.json`,
      roundsPath: `revised_v1/matched_fnn/${task}/fedavg/rounds.json`,
      selectionPath: `revised_v1/matched_fnn/${task}/selection.json`,
      bytes: "array",
      seed: null,
      note: "Sequential Flower FedAvg trained with a budget matched to the centralized and local-only models.",
    },
  ];
  if (task === "cardiovascular") {
    runs.push(
      {
        id: PRELIM_RUN_ID,
        task,
        kind: "preliminary",
        label: "Preliminary 2-round demonstration (19 Nov 2026)",
        resultPath: `${PRELIM_DIR}/result.json`,
        roundsPath: `${PRELIM_DIR}/rounds.json`,
        selectionPath: null,
        bytes: "array",
        seed: 42,
        note: "Notebook smoke run. Validation split only; kept separate from the matched test comparison.",
      },
      {
        id: "seq-cardiovascular-10r",
        task,
        kind: "sequential",
        label: "Earlier 10-round sequential run",
        resultPath: `${TEN_ROUND_DIR}/result.json`,
        roundsPath: `${TEN_ROUND_DIR}/rounds.json`,
        selectionPath: null,
        bytes: "array",
        seed: 42,
        note: "Separate exploratory run. Validation split only; not part of the matched comparison.",
      },
    );
  }
  return runs;
}

const NETWORK_RE = /^revised_v1\/network_fedavg\/([a-z_]+)\/seed_(\d+)\/result\.json$/;

export function listRuns(task: TaskId, manifest: Manifest | null): RunDef[] {
  const network: RunDef[] = [];
  for (const path of Object.keys(manifest?.files ?? {})) {
    const m = NETWORK_RE.exec(path);
    if (!m || m[1] !== task) continue;
    const seed = Number(m[2]);
    network.push({
      id: `network-${task}-seed${seed}`,
      task,
      kind: "network",
      label: `Networked FedAvg, seed ${seed}`,
      resultPath: path,
      roundsPath: path.replace(/result\.json$/, "rounds.json"),
      selectionPath: null,
      bytes: "tcp",
      seed,
      note: "Localhost gRPC validation study; bytes are measured TCP payload.",
    });
  }
  network.sort((a, b) => (a.seed ?? 0) - (b.seed ?? 0));
  return [...fixedRuns(task), ...network];
}

export const runAvailable = (run: RunDef, manifest: Manifest | null) => manifest?.files[run.resultPath]?.status === "staged";

/** Default run: the requested one if it belongs to the task, else the first available. */
export function pickRun(task: TaskId, requested: string | null, manifest: Manifest | null): RunDef | null {
  const runs = listRuns(task, manifest);
  return runs.find((r) => r.id === requested) ?? runs.find((r) => runAvailable(r, manifest)) ?? runs[0] ?? null;
}
