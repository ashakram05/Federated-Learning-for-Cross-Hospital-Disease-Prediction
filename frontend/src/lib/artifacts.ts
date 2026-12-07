import { useEffect, useState } from "react";
import { ArtifactError } from "./parse";

export type Loaded<T> =
  | { status: "loading"; path: string }
  | { status: "missing"; path: string }
  | { status: "invalid"; path: string; error: string }
  | { status: "ok"; path: string; data: T };

export interface ManifestEntry {
  status: "staged" | "missing" | "rejected";
  reason?: string;
  bytes?: number;
  sha256?: string;
}
export interface Manifest {
  generated_at: string | null;
  files: Record<string, ManifestEntry>;
}

type Raw = { kind: "missing" } | { kind: "invalid"; error: string } | { kind: "json"; value: unknown };

const BASE = `${import.meta.env?.BASE_URL ?? "./"}artifacts/`;
const rawCache = new Map<string, Promise<Raw>>();

/** Fetch an artifact once; never throws. Exported for tests via the fetcher argument. */
export async function fetchRaw(path: string, fetcher: typeof fetch = fetch): Promise<Raw> {
  try {
    const res = await fetcher(BASE + path, { cache: "no-cache" });
    if (res.status === 404) return { kind: "missing" };
    if (!res.ok) return { kind: "invalid", error: `HTTP ${res.status}` };
    const text = await res.text();
    // Dev servers may answer unknown paths with index.html.
    if (/^\s*</.test(text)) return { kind: "missing" };
    try {
      return { kind: "json", value: JSON.parse(text) };
    } catch {
      return { kind: "invalid", error: "file is not valid JSON" };
    }
  } catch (error) {
    return { kind: "invalid", error: `could not be read (${(error as Error).message})` };
  }
}

function getRaw(path: string): Promise<Raw> {
  let p = rawCache.get(path);
  if (!p) {
    p = fetchRaw(path);
    rawCache.set(path, p);
  }
  return p;
}

export function interpret<T>(path: string, raw: Raw, parse: (v: unknown) => T, manifest?: Manifest | null): Loaded<T> {
  const entry = manifest?.files[path];
  if (entry?.status === "rejected") return { status: "invalid", path, error: `withheld at staging: ${entry.reason}` };
  if (raw.kind === "missing") return { status: "missing", path };
  if (raw.kind === "invalid") return { status: "invalid", path, error: raw.error };
  try {
    return { status: "ok", path, data: parse(raw.value) };
  } catch (error) {
    if (error instanceof ArtifactError || error instanceof TypeError) return { status: "invalid", path, error: error.message };
    throw error;
  }
}

/** Load and validate one artifact. Returns a loading state immediately when the path changes, so stale data never shows. */
export function useArtifact<T>(path: string | null, parse: (v: unknown) => T): Loaded<T> | null {
  const manifest = useManifest();
  const [state, setState] = useState<Loaded<T> | null>(null);
  useEffect(() => {
    if (!path) return;
    let live = true;
    getRaw(path).then((raw) => {
      if (live) setState(interpret(path, raw, parse, manifest.status === "ok" ? manifest.data : null));
    });
    return () => {
      live = false;
    };
    // parse functions are module-level constants
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, manifest.status]);
  if (!path) return null;
  if (!state || state.path !== path) return { status: "loading", path };
  return state;
}

function parseManifest(v: unknown): Manifest {
  if (typeof v !== "object" || v === null || typeof (v as Manifest).files !== "object") throw new ArtifactError("manifest has no files");
  const m = v as { generated_at?: unknown; files: Record<string, ManifestEntry> };
  return { generated_at: typeof m.generated_at === "string" ? m.generated_at : null, files: m.files };
}

let manifestState: Loaded<Manifest> = { status: "loading", path: "manifest.json" };
const listeners = new Set<() => void>();
let manifestStarted = false;

export function useManifest(): Loaded<Manifest> {
  const [, force] = useState(0);
  useEffect(() => {
    const l = () => force((n) => n + 1);
    listeners.add(l);
    if (!manifestStarted) {
      manifestStarted = true;
      getRaw("manifest.json").then((raw) => {
        manifestState = interpret("manifest.json", raw, parseManifest);
        listeners.forEach((fn) => fn());
      });
    }
    return () => {
      listeners.delete(l);
    };
  }, []);
  return manifestState;
}

export function isStaged(manifest: Loaded<Manifest>, path: string): boolean {
  return manifest.status === "ok" && manifest.data.files[path]?.status === "staged";
}
