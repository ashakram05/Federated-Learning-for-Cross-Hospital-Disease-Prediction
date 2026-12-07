// Validators for saved research artifacts. Every artifact passes through one of
// these at the loading boundary. Required structure throws ArtifactError; an
// optional field that is absent or of the wrong type becomes null, which the
// UI shows as "Unavailable" (distinct from a recorded zero).

export class ArtifactError extends Error {}

export type Obj = Record<string, unknown>;
export const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);

export function obj(v: unknown, at: string): Obj {
  if (!isObj(v)) throw new ArtifactError(`${at} should be an object`);
  return v;
}
export function arr(v: unknown, at: string): unknown[] {
  if (!Array.isArray(v)) throw new ArtifactError(`${at} should be a list`);
  return v;
}
export function num(v: unknown, at: string): number {
  if (typeof v !== "number" || !Number.isFinite(v)) throw new ArtifactError(`${at} should be a finite number`);
  return v;
}
export function int(v: unknown, at: string): number {
  const n = num(v, at);
  if (!Number.isInteger(n) || n < 0) throw new ArtifactError(`${at} should be a non-negative whole number`);
  return n;
}
export const optNum = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
export const optInt = (v: unknown): number | null => (typeof v === "number" && Number.isInteger(v) && v >= 0 ? v : null);
export const optStr = (v: unknown): string | null => (typeof v === "string" ? v : null);
export const strList = (v: unknown): string[] => (Array.isArray(v) ? v.filter((s): s is string => typeof s === "string") : []);

export type Hospital = "A" | "B" | "C";
export const HOSPITALS: Hospital[] = ["A", "B", "C"];
function hospital(v: unknown, at: string): Hospital {
  if (v === "A" || v === "B" || v === "C") return v;
  throw new ArtifactError(`${at} should be hospital A, B or C`);
}

// ---- Metrics -------------------------------------------------------------

export type Confusion = [[number, number], [number, number]];
export interface Metrics {
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  roc_auc: number | null;
  average_precision: number | null;
  binary_crossentropy: number | null;
  confusion: Confusion | null;
}

function confusion(v: unknown): Confusion | null {
  if (!Array.isArray(v) || v.length !== 2) return null;
  const rows = v.map((r) => (Array.isArray(r) && r.length === 2 ? r.map(optInt) : null));
  if (rows.some((r) => !r || r.some((c) => c === null))) return null;
  return rows as Confusion;
}

export function metrics(v: unknown, at: string): Metrics {
  const m = obj(v, at);
  return {
    accuracy: optNum(m.accuracy),
    precision: optNum(m.precision),
    recall: optNum(m.recall),
    f1: optNum(m.f1),
    roc_auc: optNum(m.roc_auc),
    average_precision: optNum(m.average_precision),
    binary_crossentropy: optNum(m.binary_crossentropy),
    confusion: confusion(m.confusion_matrix_labels_0_1),
  };
}
const optMetrics = (v: unknown, at: string): Metrics | null => (isObj(v) ? metrics(v, at) : null);

function classCounts(v: unknown, at: string): { 0: number; 1: number } {
  const c = obj(v, at);
  return { 0: int(c["0"], `${at}.0`), 1: int(c["1"], `${at}.1`) };
}

// ---- Partition summary -----------------------------------------------------

export interface PartitionClient {
  hospital: Hospital;
  sample_count: number;
  class_counts: { 0: number; 1: number };
}
export interface Partition {
  status: string | null;
  seed: number | null;
  alpha: number | null;
  method: string | null;
  target: string | null;
  index_definition: string | null;
  clients: PartitionClient[];
}
export type PartitionSummary = Partial<Record<"cardiovascular" | "diabetes", Partition>>;

function partition(v: unknown, at: string): Partition {
  const p = obj(v, at);
  const clients = arr(p.clients, `${at}.clients`).map((c, i) => {
    const o = obj(c, `${at}.clients[${i}]`);
    const client: PartitionClient = {
      hospital: hospital(o.hospital, `${at}.clients[${i}].hospital`),
      sample_count: int(o.sample_count, `${at}.clients[${i}].sample_count`),
      class_counts: classCounts(o.class_counts, `${at}.clients[${i}].class_counts`),
    };
    if (client.class_counts[0] + client.class_counts[1] !== client.sample_count) {
      throw new ArtifactError(`Hospital ${client.hospital}: class counts do not add up to sample_count`);
    }
    return client;
  });
  return {
    status: optStr(p.status),
    seed: optNum(p.seed),
    alpha: optNum(p.alpha),
    method: optStr(p.method),
    target: optStr(p.target),
    index_definition: optStr(p.index_definition),
    clients,
  };
}

export function parsePartitionSummary(v: unknown): PartitionSummary {
  const o = obj(v, "summary");
  const out: PartitionSummary = {};
  for (const d of ["cardiovascular", "diabetes"] as const) if (o[d] !== undefined) out[d] = partition(o[d], d);
  return out;
}

// ---- Centralized baselines -------------------------------------------------

export interface SplitRows {
  train: number | null;
  validation: number | null;
  test: number | null;
}
const splitRows = (v: unknown): SplitRows => {
  const o = isObj(v) ? v : {};
  return { train: optInt(o.train), validation: optInt(o.validation), test: optInt(o.test) };
};

export interface Baseline {
  experiment: string | null;
  status: string | null;
  features: string[];
  threshold: number | null;
  split_rows: SplitRows;
  test: Metrics;
  validation: Metrics | null;
  selection: string | null;
  limitations: string[];
}
export function parseBaseline(v: unknown): Baseline {
  const o = obj(v, "baseline");
  return {
    experiment: optStr(o.experiment),
    status: optStr(o.status),
    features: strList(o.features),
    threshold: optNum(o.decision_threshold),
    split_rows: splitRows(o.split_rows),
    test: metrics(o.metrics, "metrics"),
    validation: optMetrics(o.validation_metrics, "validation_metrics"),
    selection: optStr(o.selection),
    limitations: strList(o.limitations),
  };
}

export interface FnnResult extends Baseline {
  selected_epoch: number | null;
  parameter_count: number | null;
}
export function parseFnn(v: unknown): FnnResult {
  const o = obj(v, "result");
  return { ...parseBaseline(v), selected_epoch: optInt(o.selected_epoch), parameter_count: optInt(o.parameter_count) };
}

// ---- Round histories (sequential and network) -------------------------------

export interface RoundClient {
  hospital: Hospital;
  samples: number | null;
  loss: number | null;
  payload_bytes: number | null;
  tcp_payload_bytes: number | null;
}
export interface Round {
  round: number;
  clients: RoundClient[];
  validation: Metrics | null;
}
export function parseRounds(v: unknown, at = "rounds"): Round[] {
  const rounds = arr(v, at).map((r, i) => {
    const o = obj(r, `${at}[${i}]`);
    return {
      round: int(o.round, `${at}[${i}].round`),
      clients: arr(o.clients, `${at}[${i}].clients`).map((c, j) => {
        const co = obj(c, `${at}[${i}].clients[${j}]`);
        return {
          hospital: hospital(co.hospital, `${at}[${i}].clients[${j}].hospital`),
          samples: optInt(co.samples),
          loss: optNum(co.loss),
          payload_bytes: optInt(co.payload_bytes),
          tcp_payload_bytes: optInt(co.tcp_payload_bytes),
        };
      }),
      // Sequential runs record "validation_metrics"; the network runs record "validation".
      validation: optMetrics(o.validation_metrics ?? o.validation, `${at}[${i}].validation_metrics`),
    };
  });
  rounds.forEach((r, i) => {
    if (i > 0 && r.round <= rounds[i - 1].round) throw new ArtifactError(`${at}: round numbers are not increasing`);
  });
  return rounds;
}

export interface RunResult {
  status: string | null;
  experiment: string | null;
  task: string | null;
  configured_rounds: number | null;
  completed_rounds: number | null;
  local_epochs: number | null;
  batch_size: number | null;
  seed: number | null;
  alpha: number | null;
  threshold: number | null;
  optimizer_state: string | null;
  selection: string | null;
  selected_round: number | null;
  validation: Metrics | null;
  validation_rows: number | null;
  test_evaluated: boolean | null;
  transport: string | null;
  /** Network runs: per-hospital measured TCP bytes, as recorded. */
  traffic: { hospital: Hospital; upload: number | null; download: number | null }[] | null;
  /** Network runs: training rows per hospital, as recorded. */
  training_rows: Partial<Record<Hospital, number | null>> | null;
  total_tcp_payload_bytes: number | null;
  measurement: string | null;
  elapsed_seconds: number | null;
  tls: { version: string | null; server_identity: string | null; untrusted_rejected: boolean | null } | null;
  history: Round[] | null;
  data_sha256: { train: string | null; validation: string | null } | null;
  limitations: string[];
}
export function parseRunResult(v: unknown): RunResult {
  const o = obj(v, "result");
  const sha = isObj(o.data_sha256) ? { train: optStr(o.data_sha256.train), validation: optStr(o.data_sha256.validation) } : null;
  return {
    status: optStr(o.status),
    experiment: optStr(o.experiment),
    task: optStr(o.task),
    configured_rounds: optInt(o.rounds) ?? optInt(o.configured_rounds),
    completed_rounds: optInt(o.completed_rounds),
    local_epochs: optInt(o.local_epochs),
    batch_size: optInt(o.batch_size),
    seed: optNum(o.seed),
    alpha: optNum(o.alpha),
    threshold: optNum(o.decision_threshold) ?? optNum(o.threshold),
    optimizer_state: optStr(o.optimizer_state),
    selection: optStr(o.selection),
    selected_round: optInt(o.selected_round),
    // Network runs record their end-of-run validation metrics as "final_validation".
    validation: optMetrics(o.validation_metrics ?? o.final_validation, "validation_metrics"),
    validation_rows: optInt(o.validation_rows),
    test_evaluated: typeof o.test_evaluated === "boolean" ? o.test_evaluated : null,
    transport: optStr(o.transport) ?? optStr(o.transport_security),
    traffic: isObj(o.traffic)
      ? HOSPITALS.filter((h) => isObj((o.traffic as Obj)[h])).map((h) => {
          const t = (o.traffic as Obj)[h] as Obj;
          return { hospital: h, upload: optInt(t.upload_bytes), download: optInt(t.download_bytes) };
        })
      : null,
    training_rows: isObj(o.training_rows)
      ? Object.fromEntries(HOSPITALS.filter((h) => h in (o.training_rows as Obj)).map((h) => [h, optInt((o.training_rows as Obj)[h])]))
      : null,
    total_tcp_payload_bytes: optInt(o.total_tcp_payload_bytes),
    measurement: optStr(o.measurement),
    elapsed_seconds: optNum(o.elapsed_seconds),
    tls: isObj(o.tls_validation)
      ? {
          version: optStr(o.tls_validation.version),
          server_identity: optStr(o.tls_validation.verified_server_identity),
          untrusted_rejected: typeof o.tls_validation.untrusted_certificate_rejected === "boolean" ? o.tls_validation.untrusted_certificate_rejected : null,
        }
      : null,
    history: o.history === undefined ? null : parseRounds(o.history, "history"),
    data_sha256: sha,
    limitations: strList(o.limitations),
  };
}

// ---- Local-only FNN (preliminary, validation split) -------------------------

export interface LocalFnn {
  task: string | null;
  data_sha256: { train: string | null; validation: string | null } | null;
  validation_rows: number | null;
  epochs: number | null;
  threshold: number | null;
  optimizer_state: string | null;
  hospitals: { hospital: Hospital; training_samples: number | null; validation: Metrics }[];
}
export function parseLocalFnn(v: unknown): LocalFnn {
  const o = obj(v, "local result");
  const r = parseRunResult(v);
  return {
    task: r.task,
    data_sha256: r.data_sha256,
    validation_rows: r.validation_rows,
    epochs: optInt(o.epochs),
    threshold: r.threshold,
    optimizer_state: r.optimizer_state,
    hospitals: arr(o.hospitals, "hospitals").map((h, i) => {
      const ho = obj(h, `hospitals[${i}]`);
      return {
        hospital: hospital(ho.hospital, `hospitals[${i}].hospital`),
        training_samples: optInt(ho.training_samples),
        validation: metrics(ho.validation_metrics, `hospitals[${i}].validation_metrics`),
      };
    }),
  };
}

// ---- Matched held-out FNN comparison -----------------------------------------

export const MATCHED_MODELS = ["centralized", "fedavg", "hospital_A", "hospital_B", "hospital_C"] as const;
export type MatchedModel = (typeof MATCHED_MODELS)[number];
export interface Matched {
  task: string | null;
  test_rows: number | null;
  max_passes_per_training_row: number | null;
  models: Record<MatchedModel, { threshold: number | null; test: Metrics | null } | null>;
}
export function parseMatched(v: unknown): Matched {
  const o = obj(v, "matched result");
  const models = obj(o.models, "models");
  const out = {} as Matched["models"];
  for (const key of MATCHED_MODELS) {
    const m = models[key];
    out[key] = isObj(m) ? { threshold: optNum(m.threshold), test: optMetrics(m.test, `models.${key}.test`) } : null;
  }
  return {
    task: optStr(o.task),
    test_rows: optInt(o.test_rows),
    max_passes_per_training_row: optNum(o.max_passes_per_training_row),
    models: out,
  };
}

export interface Selection {
  selected_round: number | null;
  criterion: string | null;
  /** Threshold the held-out comparison used for the FedAvg model (validation-selected for diabetes). */
  comparison_threshold: number | null;
  threshold_rule: string | null;
}
/**
 * The matched selection.json records one entry per model under "models"; the
 * FedAvg entry's selected_step is its selected round.
 */
export function parseSelection(v: unknown): Selection {
  const o = obj(v, "selection");
  const fed = isObj(o.models) && isObj(o.models.fedavg) ? o.models.fedavg : {};
  return {
    selected_round: optInt(o.selected_round) ?? optInt(o.round) ?? optInt(fed.selected_step),
    criterion: optStr(o.criterion) ?? optStr(o.selection) ?? optStr(o.rule) ?? optStr(o.checkpoint_rule),
    comparison_threshold: optNum(fed.threshold),
    threshold_rule: optStr(o.threshold_rule),
  };
}

// ---- Network study summary ---------------------------------------------------

/** One metric across seeds: per-seed values in seed order plus recorded mean and sample SD. */
export interface SeedSeries {
  values: (number | null)[] | null;
  mean: number | null;
  sd: number | null;
  /** Set when per-seed values exist but cannot be matched to the seed list. */
  mismatch: string | null;
}
export interface NetworkSummary {
  seeds: number[];
  rounds: number | null;
  transport: string | null;
  tasks: Record<string, Obj>;
}
export function parseNetworkSummary(v: unknown): NetworkSummary {
  const o = obj(v, "network summary");
  const seeds = arr(o.seeds, "seeds").map((s, i) => int(s, `seeds[${i}]`));
  if (new Set(seeds).size !== seeds.length) throw new ArtifactError("seeds contains duplicates");
  const tasks = obj(o.tasks, "tasks");
  const out: Record<string, Obj> = {};
  for (const [k, t] of Object.entries(tasks)) if (isObj(t)) out[k] = t;
  return { seeds, rounds: optInt(o.rounds), transport: optStr(o.transport), tasks: out };
}

/**
 * Read a metric for a task. Accepts either a per-seed array, or an object with
 * values/per_seed plus mean and sd/sample_sd/std. Sibling keys `${key}_mean`
 * and `${key}_sd` are also read. Values are never computed here.
 */
export function seedSeries(summary: NetworkSummary, task: Obj, key: string): SeedSeries | null {
  const entry = task[key];
  let raw: unknown = entry;
  let mean = optNum(task[`${key}_mean`]);
  let sd = optNum(task[`${key}_sd`]) ?? optNum(task[`${key}_sample_sd`]);
  if (isObj(entry)) {
    raw = entry.values ?? entry.per_seed;
    mean = optNum(entry.mean) ?? mean;
    sd = optNum(entry.sample_sd) ?? optNum(entry.sd) ?? optNum(entry.std) ?? sd;
  }
  if (raw === undefined && mean === null && sd === null) return null;
  let values: (number | null)[] | null = null;
  let mismatch: string | null = null;
  if (Array.isArray(raw)) {
    if (raw.length !== summary.seeds.length) {
      mismatch = `${raw.length} values for ${summary.seeds.length} seeds`;
    } else {
      values = raw.map(optNum);
    }
  }
  return { values, mean, sd, mismatch };
}

/** Flatten primitive fields of an object (one nesting level) for evidence displays. */
export function primitiveEntries(v: unknown, prefix = "", depth = 0): [string, string | number | boolean | null][] {
  if (!isObj(v)) return [];
  return Object.entries(v).flatMap(([k, val]): [string, string | number | boolean | null][] => {
    const key = prefix ? `${prefix}.${k}` : k;
    if (val === null || ["string", "number", "boolean"].includes(typeof val)) return [[key, val as string | number | boolean | null]];
    if (isObj(val) && depth < 1) return primitiveEntries(val, key, depth + 1);
    return [];
  });
}
