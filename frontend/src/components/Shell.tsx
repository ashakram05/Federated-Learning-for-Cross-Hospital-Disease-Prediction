import type { ReactNode } from "react";
import { useApp, type Page } from "../lib/state";
import { TASKS, TASK_IDS, type TaskId } from "../lib/tasks";

const NAV: { page: Page; label: string; icon: string; workspace: "coordinator" | "hospital" | "both" }[] = [
  { page: "overview", label: "Project Overview", icon: "◎", workspace: "both" },
  { page: "coordinator", label: "Coordinator Console", icon: "▦", workspace: "coordinator" },
  { page: "setup", label: "Experiment Setup", icon: "✎", workspace: "coordinator" },
  { page: "monitor", label: "Training Monitor", icon: "↻", workspace: "coordinator" },
  { page: "hospital", label: "Hospital Workspace", icon: "✚", workspace: "hospital" },
  { page: "results", label: "Results & Reports", icon: "▤", workspace: "both" },
];

export function Brand() {
  const { href } = useApp();
  return (
    <a className="brand" href={href("overview")}>
      <span className="brand-mark" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="22" height="22">
          <circle cx="12" cy="5" r="3" />
          <circle cx="5" cy="18" r="3" />
          <circle cx="19" cy="18" r="3" />
          <path d="M12 8 L6 15 M12 8 L18 15" strokeWidth="1.6" />
        </svg>
      </span>
      <span>
        CareFL
        <small>Federated learning research prototype</small>
      </span>
    </a>
  );
}

export function TaskSelect({ compact = false }: { compact?: boolean }) {
  const { task, set } = useApp();
  return (
    <label className={`task-select ${compact ? "compact" : ""}`}>
      <span>Task</span>
      <select value={task} onChange={(e) => set({ task: e.target.value as TaskId })}>
        {TASK_IDS.map((t) => (
          <option key={t} value={t}>
            {TASKS[t].label} ({TASKS[t].features} features)
          </option>
        ))}
      </select>
    </label>
  );
}

export function PrototypeStrip() {
  return (
    <p className="strip">
      Academic research prototype · Simulated hospitals · Public datasets · <strong>No clinical validation</strong>
    </p>
  );
}

export function Shell({ children }: { children: ReactNode }) {
  const { page, href, task } = useApp();
  const workspace = page === "hospital" ? "hospital" : "coordinator";
  return (
    <div className="shell">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <aside className="sidebar" aria-label="Main navigation">
        <Brand />
        <nav aria-label="Workspace">
          <p className="nav-label" id="ws-label">
            Workspace <span className="muted">(demo switch)</span>
          </p>
          <div className="ws-switch" role="group" aria-labelledby="ws-label">
            <a href={href("coordinator")} aria-current={workspace === "coordinator" ? "true" : undefined}>
              Coordinator
            </a>
            <a href={href("hospital")} aria-current={workspace === "hospital" ? "true" : undefined}>
              Hospital
            </a>
          </div>
        </nav>
        <nav aria-label="Screens">
          <ul className="nav">
            {NAV.map((n) => (
              <li key={n.page}>
                <a href={href(n.page)} aria-current={page === n.page ? "page" : undefined} className={n.workspace !== "both" && n.workspace !== workspace ? "dim" : undefined}>
                  <span aria-hidden="true" className="nav-icon">
                    {n.icon}
                  </span>
                  {n.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
        <div className="sidebar-foot small">
          <p>
            Current task: <strong>{TASKS[task].short}</strong>
          </p>
          <p className="muted">Revised v1 protocol · group-disjoint train/validation/test splits · seed 42</p>
        </div>
      </aside>
      <div className="main-col">
        <header className="topbar">
          <PrototypeStrip />
          <TaskSelect />
        </header>
        <main id="main" tabIndex={-1}>
          {children}
        </main>
      </div>
    </div>
  );
}

export function PageHead({ eyebrow, title, lead, actions }: { eyebrow: string; title: string; lead?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="page-head">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        {lead && <p className="lead">{lead}</p>}
      </div>
      {actions && <div className="actions">{actions}</div>}
    </div>
  );
}
