// Copy an explicit allowlist of aggregate result JSON from ../results into
// public/artifacts so the built app needs no Python, API or training run.
//
// Only paths matched below are staged. Each file must parse as JSON, stay under
// a size cap, and contain no long numeric arrays (which would suggest model
// weights or per-row data rather than aggregate metrics). Source files in
// results/ are only read, never modified.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const RESULTS = resolve(here, "..", "..", "results");
const OUT = resolve(here, "..", "public", "artifacts");
const MAX_BYTES = 512 * 1024;
const MAX_NUMERIC_ARRAY = 1000;
const TASKS = ["cardiovascular", "diabetes_full", "diabetes_reduced"];

/** Fixed paths, relative to results/. Missing files are recorded, not errors. */
export const FIXED = [
  "revised_partition_summary.json",
  "revised_v1/cardiovascular/centralized_baseline.json",
  "revised_v1/diabetes/centralized_baseline_full.json",
  "revised_v1/diabetes/centralized_baseline_reduced.json",
  ...TASKS.map((t) => `revised_v1/fnn/${t}/result.json`),
  "revised_v1/local_fnn/cardiovascular/result.json",
  "revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/cardiovascular/result.json",
  "revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/cardiovascular/rounds.json",
  "revised_v1/fedavg/cardiovascular_10_rounds/result.json",
  "revised_v1/fedavg/cardiovascular_10_rounds/rounds.json",
  ...TASKS.flatMap((t) => [
    `revised_v1/matched_fnn/${t}/result.json`,
    `revised_v1/matched_fnn/${t}/selection.json`,
    `revised_v1/matched_fnn/${t}/fedavg/result.json`,
    `revised_v1/matched_fnn/${t}/fedavg/rounds.json`,
  ]),
  "revised_v1/network_fedavg/summary.json",
  "revised_v1/network_fedavg_tls_verified/summary.json",
  "revised_v1/network_fedavg_tls_verified/diabetes_full/seed_42/result.json",
];

/** Discovered paths: per-seed network runs, whose seeds are not known in advance. */
export const PATTERNS = [
  /^revised_v1\/network_fedavg\/(cardiovascular|diabetes_full|diabetes_reduced)\/seed_\d+\/(rounds|result)\.json$/,
];

function walk(dir) {
  if (!existsSync(dir)) return [];
  return readdirSync(dir).flatMap((name) => {
    const full = join(dir, name);
    return statSync(full).isDirectory() ? walk(full) : [full];
  });
}

function longestNumericArray(value) {
  if (Array.isArray(value)) {
    const own = value.every((v) => typeof v === "number") ? value.length : 0;
    return Math.max(own, ...value.map(longestNumericArray), 0);
  }
  if (value && typeof value === "object") return Math.max(0, ...Object.values(value).map(longestNumericArray));
  return 0;
}

export function checkArtifact(path, text) {
  if (Buffer.byteLength(text) > MAX_BYTES) return `larger than ${MAX_BYTES} bytes`;
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    return `invalid JSON (${error.message})`;
  }
  const longest = longestNumericArray(parsed);
  if (longest > MAX_NUMERIC_ARRAY) return `numeric array of length ${longest} looks like non-aggregate data`;
  return null;
}

function main() {
  const discovered = walk(join(RESULTS, "revised_v1", "network_fedavg"))
    .map((f) => relative(RESULTS, f).split(sep).join("/"))
    .filter((p) => PATTERNS.some((re) => re.test(p)));
  const wanted = [...new Set([...FIXED, ...discovered])].sort();

  rmSync(OUT, { recursive: true, force: true });
  mkdirSync(OUT, { recursive: true });

  const manifest = { generated_at: new Date().toISOString(), source: "results/", files: {} };
  for (const path of wanted) {
    const source = join(RESULTS, ...path.split("/"));
    if (!existsSync(source)) {
      manifest.files[path] = { status: "missing" };
      continue;
    }
    const text = readFileSync(source, "utf8").replace(/^﻿/, "");
    const problem = checkArtifact(path, text);
    if (problem) {
      // Withhold the file; the UI shows it as invalid with this reason.
      manifest.files[path] = { status: "rejected", reason: problem };
      continue;
    }
    const target = join(OUT, ...path.split("/"));
    mkdirSync(dirname(target), { recursive: true });
    writeFileSync(target, text);
    manifest.files[path] = {
      status: "staged",
      bytes: Buffer.byteLength(text),
      sha256: createHash("sha256").update(text).digest("hex"),
    };
  }
  writeFileSync(join(OUT, "manifest.json"), JSON.stringify(manifest, null, 2));

  const counts = Object.values(manifest.files).reduce((acc, f) => ({ ...acc, [f.status]: (acc[f.status] ?? 0) + 1 }), {});
  console.log(`Staged artifacts into public/artifacts: ${JSON.stringify(counts)}`);
  for (const [path, f] of Object.entries(manifest.files)) if (f.status === "rejected") console.warn(`  rejected ${path}: ${f.reason}`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
