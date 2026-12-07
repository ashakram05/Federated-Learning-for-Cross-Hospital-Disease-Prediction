// App navigation and shared selections live in the URL hash
// (#/page?task=...&hospital=...&run=...), so every view reads the same task,
// hospital and run, and evaluators can deep-link a screen.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { Hospital } from "./parse";
import { isTaskId, type TaskId } from "./tasks";

export type Page = "overview" | "coordinator" | "setup" | "monitor" | "hospital" | "results";
const PAGES: Page[] = ["overview", "coordinator", "setup", "monitor", "hospital", "results"];

export interface ExperimentConfig {
  task: TaskId;
  hospitals: Hospital[];
  rounds: number;
  localEpochs: number;
}

interface Location {
  page: Page;
  params: URLSearchParams;
}

function readHash(): Location {
  const raw = window.location.hash.replace(/^#\/?/, "");
  const [path, query = ""] = raw.split("?");
  const page = (PAGES as string[]).includes(path) ? (path as Page) : "overview";
  return { page, params: new URLSearchParams(query) };
}

interface AppState {
  page: Page;
  task: TaskId;
  hospital: Hospital;
  runId: string | null;
  mode: "preview" | "replay";
  section: string | null;
  config: ExperimentConfig | null;
  setConfig: (c: ExperimentConfig) => void;
  go: (page: Page, patch?: Partial<Record<"task" | "hospital" | "run" | "mode" | "section", string | null>>) => void;
  set: (patch: Partial<Record<"task" | "hospital" | "run" | "mode" | "section", string | null>>) => void;
  href: (page: Page, patch?: Partial<Record<"task" | "hospital" | "run" | "mode" | "section", string | null>>) => string;
}

const Ctx = createContext<AppState | null>(null);

export function AppStateProvider({ children }: { children: ReactNode }) {
  const [loc, setLoc] = useState(readHash);
  const [config, setConfig] = useState<ExperimentConfig | null>(null);

  useEffect(() => {
    const onHash = () => setLoc(readHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const href = useCallback<AppState["href"]>(
    (page, patch = {}) => {
      const params = new URLSearchParams(loc.params);
      // Task and hospital persist across screens; section is per-visit.
      params.delete("section");
      for (const [k, v] of Object.entries(patch)) {
        if (v === null || v === undefined) params.delete(k);
        else params.set(k, v);
      }
      const q = params.toString();
      return `#/${page === "overview" ? "" : page}${q ? `?${q}` : ""}`;
    },
    [loc.params],
  );

  const value = useMemo<AppState>(() => {
    const t = loc.params.get("task");
    const h = loc.params.get("hospital");
    return {
      page: loc.page,
      task: isTaskId(t) ? t : "cardiovascular",
      hospital: h === "B" || h === "C" ? h : "A",
      runId: loc.params.get("run"),
      mode: loc.params.get("mode") === "replay" ? "replay" : "preview",
      section: loc.params.get("section"),
      config,
      setConfig,
      href,
      go: (page, patch) => {
        window.location.hash = href(page, patch);
      },
      // Changing task clears the run, which belongs to one task.
      set: (patch) => {
        const p = "task" in patch && patch.task !== loc.params.get("task") ? { run: null, ...patch } : patch;
        window.location.hash = href(loc.page, p);
      },
    };
  }, [loc, config, href]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useApp(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp outside provider");
  return v;
}
