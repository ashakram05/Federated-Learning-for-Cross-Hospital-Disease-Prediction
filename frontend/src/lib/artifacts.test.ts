// Checks run against the real files in ../results (no ML dependencies needed).
// Synthetic objects below are test inputs only; the app never bundles them.
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { checkArtifact } from "../../scripts/stage-artifacts.mjs";
import { buildSteps } from "../pages/Monitor";
import { validate } from "../pages/Setup";
import { roundBytes } from "../components/run";
import { fetchRaw, interpret } from "./artifacts";
import {
  ArtifactError,
  parseBaseline,
  parseLocalFnn,
  parseMatched,
  parseNetworkSummary,
  parsePartitionSummary,
  parseRounds,
  parseRunResult,
  parseSelection,
  seedSeries,
} from "./parse";
import { listRuns, pickRun, PRELIM_RUN_ID } from "./runs";
import { LOCAL_FNN_PATH, matchedPath, NETWORK_SUMMARY_PATH, PARTITION_PATH, TASKS, TASK_IDS, TLS_RESULT_PATH } from "./tasks";

const RESULTS = resolve(dirname(fileURLToPath(import.meta.url)), "../../../results");
const raw = (p: string) => JSON.parse(readFileSync(resolve(RESULTS, p), "utf8").replace(/^﻿/, ""));

describe("real artifacts", () => {
  it("partition summary matches source counts for every hospital", () => {
    const src = raw(PARTITION_PATH);
    const s = parsePartitionSummary(src);
    for (const d of ["cardiovascular", "diabetes"] as const) {
      expect(s[d]!.clients.map((c) => c.sample_count)).toEqual(src[d].clients.map((c: { sample_count: number }) => c.sample_count));
      expect(s[d]!.alpha).toBe(src[d].alpha);
      expect(s[d]!.seed).toBe(src[d].seed);
    }
    expect(s.cardiovascular!.clients[0].class_counts).toEqual({ 0: 10859, 1: 22 });
  });

  it("each task loads its own Logistic Regression metrics", () => {
    const acc = TASK_IDS.map((t) => parseBaseline(raw(TASKS[t].baselinePath)).test.accuracy);
    TASK_IDS.forEach((t, i) => expect(acc[i]).toBe(raw(TASKS[t].baselinePath).metrics.accuracy));
    // Diabetes full and reduced share allocation but have separate metric sets.
    expect(TASKS.diabetes_full.disease).toBe(TASKS.diabetes_reduced.disease);
    expect(acc[1]).not.toBe(acc[2]);
    expect(parseBaseline(raw(TASKS.cardiovascular.baselinePath)).test.confusion).toEqual(raw(TASKS.cardiovascular.baselinePath).metrics.confusion_matrix_labels_0_1);
  });

  it("keeps recorded zeros as 0 and missing fields as null", () => {
    const local = parseLocalFnn(raw(LOCAL_FNN_PATH));
    const a = local.hospitals.find((h) => h.hospital === "A")!;
    expect(a.validation.precision).toBe(0);
    expect(a.validation.recall).toBe(0);
    const lr = parseBaseline(raw(TASKS.cardiovascular.baselinePath));
    expect(lr.test.average_precision).toBeNull();
  });

  it("preliminary run rounds match the run history and the local data hashes", () => {
    const dir = "revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/cardiovascular";
    const result = parseRunResult(raw(`${dir}/result.json`));
    const rounds = parseRounds(raw(`${dir}/rounds.json`));
    expect(JSON.stringify(result.history)).toBe(JSON.stringify(rounds));
    expect(rounds.map((r) => r.round)).toEqual([1, 2]);
    expect(rounds.map((r) => r.clients.map((c) => c.hospital).join(""))).toEqual(["ABC", "ABC"]);
    expect(rounds[1].validation!.binary_crossentropy).toBeCloseTo(0.69949871301651);
    expect(parseLocalFnn(raw(LOCAL_FNN_PATH)).data_sha256).toEqual(result.data_sha256);
    expect(roundBytes(rounds[0], "array")).toBe(11524 * 3);
    expect(roundBytes(rounds[0], "tcp")).toBeNull();
  });

  it("10-round run records its selected round", () => {
    const r = parseRunResult(raw("revised_v1/fedavg/cardiovascular_10_rounds/result.json"));
    expect(r.selected_round).toBe(10);
    expect(r.history).toHaveLength(10);
  });
});

describe("matched, network and TLS artifacts", () => {
  it("matched comparison reads every model's test metrics for each task", () => {
    for (const t of TASK_IDS) {
      const src = raw(matchedPath(t));
      const m = parseMatched(src);
      expect(m.task).toBe(t);
      expect(m.test_rows).toBe(src.test_rows);
      expect(m.models.fedavg!.test!.roc_auc).toBe(src.models.fedavg.test.roc_auc);
      expect(m.models.centralized!.threshold).toBe(src.models.centralized.threshold);
    }
  });

  it("selection gives the FedAvg selected round and comparison threshold, agreeing with the run record", () => {
    for (const t of TASK_IDS) {
      const src = raw(`revised_v1/matched_fnn/${t}/selection.json`);
      const sel = parseSelection(src);
      const run = parseRunResult(raw(`revised_v1/matched_fnn/${t}/fedavg/result.json`));
      expect(sel.selected_round).toBe(src.models.fedavg.selected_step);
      expect(sel.selected_round).toBe(run.selected_round);
      expect(sel.comparison_threshold).toBe(src.models.fedavg.threshold);
      expect(sel.criterion).toBe(src.checkpoint_rule);
    }
  });

  it("network rounds read the validation metrics and results read traffic as recorded", () => {
    const dir = "revised_v1/network_fedavg/cardiovascular/seed_42";
    const rSrc = raw(`${dir}/result.json`);
    const rounds = parseRounds(raw(`${dir}/rounds.json`));
    expect(rounds[0].validation!.roc_auc).toBe(raw(`${dir}/rounds.json`)[0].validation.roc_auc);
    const r = parseRunResult(rSrc);
    expect(r.configured_rounds).toBe(rSrc.rounds);
    expect(r.total_tcp_payload_bytes).toBe(rSrc.total_tcp_payload_bytes);
    expect(r.traffic!.map((x) => x.upload)).toEqual(["A", "B", "C"].map((h) => rSrc.traffic[h].upload_bytes));
    expect(r.training_rows).toEqual(rSrc.training_rows);
    expect(r.validation!.roc_auc).toBe(rSrc.final_validation.roc_auc);
  });

  it("network summary keeps recorded per-seed values and leaves unrecorded mean/SD null", () => {
    const src = raw(NETWORK_SUMMARY_PATH);
    const s = parseNetworkSummary(src);
    expect(s.rounds).toBe(src.rounds);
    const auc = seedSeries(s, s.tasks.cardiovascular, "roc_auc")!;
    expect(auc.values).toEqual(src.tasks.cardiovascular.roc_auc.values);
    expect(auc.mean).toBe(src.tasks.cardiovascular.roc_auc.mean);
    const bytes = seedSeries(s, s.tasks.cardiovascular, "tcp_payload_bytes")!;
    expect(bytes.values).toEqual(src.tasks.cardiovascular.tcp_payload_bytes);
    expect(bytes.mean).toBeNull();
  });

  it("TLS result exposes the recorded TLS checks", () => {
    const src = raw(TLS_RESULT_PATH);
    const r = parseRunResult(src);
    expect(r.transport).toBe(src.transport_security);
    expect(r.tls).toEqual({
      version: src.tls_validation.version,
      server_identity: src.tls_validation.verified_server_identity,
      untrusted_rejected: src.tls_validation.untrusted_certificate_rejected,
    });
  });
});

describe("validation at the loading boundary", () => {
  it("rejects malformed structures", () => {
    expect(() => parsePartitionSummary({ cardiovascular: { clients: [{ hospital: "D", sample_count: 1, class_counts: { 0: 1, 1: 0 } }] } })).toThrow(ArtifactError);
    expect(() => parsePartitionSummary({ cardiovascular: { clients: [{ hospital: "A", sample_count: 5, class_counts: { 0: 1, 1: 1 } }] } })).toThrow(/add up/);
    expect(() => parseRounds([{ round: 2, clients: [] }, { round: 1, clients: [] }])).toThrow(/increasing/);
    expect(() => parseBaseline({})).toThrow(ArtifactError);
  });

  it("interprets missing, invalid, rejected and ok states independently", () => {
    const p = "x.json";
    expect(interpret(p, { kind: "missing" }, (v) => v).status).toBe("missing");
    expect(interpret(p, { kind: "invalid", error: "bad" }, (v) => v).status).toBe("invalid");
    expect(interpret(p, { kind: "json", value: {} }, parseBaseline).status).toBe("invalid");
    expect(interpret(p, { kind: "json", value: 1 }, (v) => v, { generated_at: null, files: { [p]: { status: "rejected", reason: "too big" } } })).toMatchObject({ status: "invalid", error: expect.stringContaining("too big") });
    expect(interpret(p, { kind: "json", value: 7 }, (v) => v)).toEqual({ status: "ok", path: p, data: 7 });
  });

  it("fetchRaw maps 404, HTML fallbacks and broken JSON", async () => {
    const res = (status: number, body: string) => (async () => new Response(body, { status })) as unknown as typeof fetch;
    expect(await fetchRaw("a.json", res(404, ""))).toEqual({ kind: "missing" });
    expect(await fetchRaw("a.json", res(200, "<!doctype html>"))).toEqual({ kind: "missing" });
    expect((await fetchRaw("a.json", res(200, "{bad"))).kind).toBe("invalid");
    expect(await fetchRaw("a.json", res(200, '{"a":0}'))).toEqual({ kind: "json", value: { a: 0 } });
  });

  it("matched comparison keeps absent models unavailable and checks task", () => {
    const m = parseMatched({ task: "cardiovascular", test_rows: 13723, models: { fedavg: { threshold: 0.5, test: { recall: 0 } } } });
    expect(m.models.fedavg!.test!.recall).toBe(0);
    expect(m.models.centralized).toBeNull();
    expect(() => parseMatched({ task: "x" })).toThrow(ArtifactError);
  });

  it("network seeds map to values in order, and mismatched lengths are withheld", () => {
    const s = parseNetworkSummary({ seeds: [7, 42, 99], tasks: { diabetes_full: { roc_auc: [0.1, 0.2, 0.3], roc_auc_mean: 0.2, tcp_payload_bytes: { values: [10, 20], mean: 15, sample_sd: 7.07 } } } });
    const auc = seedSeries(s, s.tasks.diabetes_full, "roc_auc")!;
    expect(auc.values).toEqual([0.1, 0.2, 0.3]);
    expect(auc.mean).toBe(0.2);
    expect(auc.sd).toBeNull();
    const bytes = seedSeries(s, s.tasks.diabetes_full, "tcp_payload_bytes")!;
    expect(bytes.values).toBeNull();
    expect(bytes.mismatch).toMatch(/2 values for 3 seeds/);
    expect(seedSeries(s, s.tasks.diabetes_full, "average_precision")).toBeNull();
    expect(() => parseNetworkSummary({ seeds: [1, 1], tasks: {} })).toThrow(/duplicates/);
  });

  it("staging rejects invalid JSON and long numeric arrays", () => {
    expect(checkArtifact("a", "{bad")).toMatch(/invalid JSON/);
    expect(checkArtifact("a", JSON.stringify({ w: Array.from({ length: 5000 }, () => 0.1) }))).toMatch(/non-aggregate/);
    expect(checkArtifact("a", JSON.stringify({ ok: [1, 2, 3] }))).toBeNull();
  });
});

describe("runs, setup and preview", () => {
  const manifest = {
    generated_at: null,
    files: {
      [`revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/cardiovascular/result.json`]: { status: "staged" as const },
      [`revised_v1/network_fedavg/diabetes_full/seed_42/result.json`]: { status: "staged" as const },
    },
  };
  it("lists runs per task and defaults to the first available", () => {
    expect(pickRun("cardiovascular", null, manifest)!.id).toBe(PRELIM_RUN_ID);
    expect(listRuns("diabetes_full", manifest).map((r) => r.id)).toEqual(["matched-diabetes_full", "network-diabetes_full-seed42"]);
    expect(listRuns("diabetes_reduced", manifest).some((r) => r.kind === "network")).toBe(false);
    // A run id from another task is ignored.
    expect(pickRun("diabetes_full", PRELIM_RUN_ID, manifest)!.task).toBe("diabetes_full");
  });

  it("validates setup budgets and hospital count", () => {
    const ok = { task: "cardiovascular" as const, hospitals: ["A", "B"] as ("A" | "B" | "C")[], rounds: "3", localEpochs: "1" };
    expect(validate(ok)).toEqual({});
    expect(validate({ ...ok, hospitals: ["A"] }).hospitals).toBeDefined();
    expect(validate({ ...ok, rounds: "0" }).rounds).toBeDefined();
    expect(validate({ ...ok, rounds: "2.5" }).rounds).toBeDefined();
    expect(validate({ ...ok, localEpochs: "-1" }).localEpochs).toBeDefined();
    expect(validate({ ...ok, rounds: "abc" }).rounds).toBeDefined();
  });

  it("builds preview steps per round for the selected clients", () => {
    const steps = buildSteps({ task: "cardiovascular", hospitals: ["A", "C"], rounds: 2, localEpochs: 1 });
    expect(steps).toHaveLength(2 * (2 + 2 + 1));
    expect(steps.filter((s) => s.phase === "received").map((s) => s.hospital)).toEqual(["A", "C", "A", "C"]);
    expect(steps[steps.length - 1]).toEqual({ round: 2, phase: "aggregate" });
  });
});
