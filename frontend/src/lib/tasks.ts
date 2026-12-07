export type TaskId = "cardiovascular" | "diabetes_full" | "diabetes_reduced";
export type Disease = "cardiovascular" | "diabetes";

export interface Task {
  id: TaskId;
  disease: Disease;
  label: string;
  short: string;
  features: number;
  dataset: string;
  /** What is and is not known about the source release, from docs/dataset-sources.md. */
  versionNote: string;
  /** What is and is not known about the 0/1 label meaning, from docs/dataset-sources.md. */
  labelNote: string;
  representation: string | null;
  classLabels: { 0: string; 1: string };
  baselinePath: string;
  fnnPath: string;
}

// Class names follow the project's own implementation and the 30 November 2026
// label check in docs/dataset-sources.md. Values are the original binary
// targets, unremapped.
const CARDIO_CLASSES = { 0: "No cardiovascular disease", 1: "Cardiovascular disease" };
const DIABETES_CLASSES = { 0: "No diabetes or prediabetes", 1: "Diabetes" };
const DIABETES_DATASET = "Diabetes Health Indicators, BRFSS 2015 (Alex Teboul; Kaggle alexteboul/diabetes-health-indicators-dataset)";
const VERSION_NOTE = (date: string) =>
  `Kaggle version 1 (initial release, ${date}), the only published version. Verified 30 November 2026: the version 1 archive matched the local file byte for byte by SHA-256. The local download date is unknown.`;
const DIABETES_LABEL_NOTE =
  `Diabetes_binary is used exactly as distributed, with no remapping. Verified 30 November 2026 by comparing the version 1 binary and three-class files row for row: class 0 holds no diabetes or pregnancy-only diabetes (213,703 rows) and all prediabetes (4,631 rows); class 1 holds diabetes only (35,346 rows). The Kaggle description says class 1 includes prediabetes, which the files contradict; the project follows the files.`;
const CARDIO_LABEL_NOTE =
  'The Kaggle description calls cardio "Presence or absence of cardiovascular disease" without stating the 0/1 coding. The project treats 1 as disease present; this is still to be confirmed against the original data dictionary.';

export const TASKS: Record<TaskId, Task> = {
  cardiovascular: {
    id: "cardiovascular",
    disease: "cardiovascular",
    label: "Cardiovascular disease",
    short: "Cardiovascular",
    features: 11,
    dataset: "Cardiovascular Disease Dataset (Kaggle sulianova/cardiovascular-disease-dataset)",
    versionNote: VERSION_NOTE("20 January 2019"),
    labelNote: CARDIO_LABEL_NOTE,
    representation: null,
    classLabels: CARDIO_CLASSES,
    baselinePath: "revised_v1/cardiovascular/centralized_baseline.json",
    fnnPath: "revised_v1/fnn/cardiovascular/result.json",
  },
  diabetes_full: {
    id: "diabetes_full",
    disease: "diabetes",
    label: "Diabetes · full features",
    short: "Diabetes full",
    features: 21,
    dataset: DIABETES_DATASET,
    versionNote: VERSION_NOTE("8 November 2021"),
    labelNote: DIABETES_LABEL_NOTE,
    representation: "Full: all 21 predictors",
    classLabels: DIABETES_CLASSES,
    baselinePath: "revised_v1/diabetes/centralized_baseline_full.json",
    fnnPath: "revised_v1/fnn/diabetes_full/result.json",
  },
  diabetes_reduced: {
    id: "diabetes_reduced",
    disease: "diabetes",
    label: "Diabetes · reduced features",
    short: "Diabetes reduced",
    features: 18,
    dataset: DIABETES_DATASET,
    versionNote: VERSION_NOTE("8 November 2021"),
    labelNote: DIABETES_LABEL_NOTE,
    representation: "Reduced: 18 predictors (drops GenHlth, PhysHlth, DiffWalk)",
    classLabels: DIABETES_CLASSES,
    baselinePath: "revised_v1/diabetes/centralized_baseline_reduced.json",
    fnnPath: "revised_v1/fnn/diabetes_reduced/result.json",
  },
};
export const TASK_IDS = Object.keys(TASKS) as TaskId[];
export const isTaskId = (v: unknown): v is TaskId => typeof v === "string" && v in TASKS;

export const PARTITION_PATH = "revised_partition_summary.json";
export const LOCAL_FNN_PATH = "revised_v1/local_fnn/cardiovascular/result.json";
export const NETWORK_SUMMARY_PATH = "revised_v1/network_fedavg/summary.json";
export const TLS_SUMMARY_PATH = "revised_v1/network_fedavg_tls_verified/summary.json";
export const TLS_RESULT_PATH = "revised_v1/network_fedavg_tls_verified/diabetes_full/seed_42/result.json";
export const matchedPath = (t: TaskId) => `revised_v1/matched_fnn/${t}/result.json`;
