import type { ReactNode } from "react";
import { useManifest, type Loaded } from "../lib/artifacts";
import { fmtInt, fmtMetric } from "../lib/format";
import type { Confusion, Metrics } from "../lib/parse";

export type BadgeKind = "saved" | "preview" | "prelim" | "unavailable" | "warning" | "ok";
const BADGE_TEXT: Record<BadgeKind, string> = {
  saved: "Saved experiment",
  preview: "Prototype preview",
  prelim: "Preliminary · validation split",
  unavailable: "Result unavailable",
  warning: "Check",
  ok: "Completed run",
};
const BADGE_ICON: Record<BadgeKind, string> = { saved: "■", preview: "◇", prelim: "△", unavailable: "○", warning: "!", ok: "✓" };

export function Badge({ kind, children }: { kind: BadgeKind; children?: ReactNode }) {
  return (
    <span className={`badge badge-${kind}`}>
      <span aria-hidden="true">{BADGE_ICON[kind]}</span> {children ?? BADGE_TEXT[kind]}
    </span>
  );
}

export function Card({
  title,
  badge,
  subtitle,
  children,
  id,
  className = "",
  level = 2,
}: {
  title: ReactNode;
  badge?: ReactNode;
  subtitle?: ReactNode;
  children: ReactNode;
  id?: string;
  className?: string;
  level?: 2 | 3;
}) {
  const H = level === 2 ? "h2" : "h3";
  return (
    <section className={`card ${className}`} id={id} aria-labelledby={id ? `${id}-title` : undefined}>
      <header className="card-head">
        <div>
          <H id={id ? `${id}-title` : undefined}>{title}</H>
          {subtitle && <p className="card-sub">{subtitle}</p>}
        </div>
        {badge && <div className="card-badges">{badge}</div>}
      </header>
      {children}
    </section>
  );
}

/** A value that may be missing: missing shows "Unavailable", a recorded zero shows 0.000. */
export function Val({ v, digits = 3, int = false }: { v: number | null | undefined; digits?: number; int?: boolean }) {
  if (v === null || v === undefined) return <span className="na">Unavailable</span>;
  return <span className="num">{int ? fmtInt(v) : fmtMetric(v, digits)}</span>;
}

export function Notice({ kind = "info", title, children }: { kind?: "info" | "warn" | "error"; title?: string; children: ReactNode }) {
  const icon = kind === "error" ? "✕" : kind === "warn" ? "!" : "i";
  return (
    <div className={`notice notice-${kind}`} role={kind === "error" ? "alert" : undefined}>
      <span className="notice-icon" aria-hidden="true">{icon}</span>
      <div>
        {title && <strong>{title} </strong>}
        {children}
      </div>
    </div>
  );
}

export function Unavailable({ path, what }: { path: string; what: string }) {
  return (
    <div className="unavailable">
      <Badge kind="unavailable" />
      <p>
        {what} has not been saved yet. When <code>results/{path}</code> exists, run <code>npm run stage</code> and reload.
      </p>
    </div>
  );
}

/** Render loading / missing / invalid states for one artifact, or the content when it is valid. */
export function ArtifactView<T>({
  loaded,
  what,
  children,
}: {
  loaded: Loaded<T> | null;
  what: string;
  children: (data: T) => ReactNode;
}) {
  if (!loaded) return null;
  switch (loaded.status) {
    case "loading":
      return (
        <p className="loading" role="status">
          Loading {what.toLowerCase()}…
        </p>
      );
    case "missing":
      return <Unavailable path={loaded.path} what={what} />;
    case "invalid":
      return (
        <Notice kind="error" title={`${what} could not be used.`}>
          <code>results/{loaded.path}</code>: {loaded.error}. Check the file, then run <code>npm run stage</code>.
        </Notice>
      );
    case "ok":
      return <>{children(loaded.data)}</>;
  }
}

export const METRIC_COLUMNS: { key: keyof Omit<Metrics, "confusion">; label: string }[] = [
  { key: "roc_auc", label: "ROC-AUC" },
  { key: "average_precision", label: "Avg. precision" },
  { key: "precision", label: "Precision" },
  { key: "recall", label: "Recall" },
  { key: "f1", label: "F1" },
  { key: "accuracy", label: "Accuracy" },
];

export interface MetricRow {
  label: ReactNode;
  threshold?: number | null;
  metrics: Metrics | null;
  highlight?: boolean;
  extra?: ReactNode;
}

export function MetricsTable({
  rows,
  caption,
  columns = METRIC_COLUMNS,
  showThreshold = true,
  extraHeader,
}: {
  rows: MetricRow[];
  caption: string;
  columns?: typeof METRIC_COLUMNS;
  showThreshold?: boolean;
  extraHeader?: string;
}) {
  return (
    <div className="table-wrap" tabIndex={0} role="region" aria-label={caption}>
      <table>
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Model</th>
            {showThreshold && <th scope="col">Threshold</th>}
            {columns.map((c) => (
              <th scope="col" key={c.key} className="numcol">
                {c.label}
              </th>
            ))}
            {extraHeader && <th scope="col">{extraHeader}</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className={r.highlight ? "row-highlight" : undefined}>
              <th scope="row">{r.label}</th>
              {showThreshold && (
                <td>
                  <Val v={r.threshold} digits={2} />
                </td>
              )}
              {columns.map((c) => (
                <td key={c.key} className="numcol">
                  {r.metrics ? <Val v={r.metrics[c.key]} /> : <span className="na">Unavailable</span>}
                </td>
              ))}
              {extraHeader && <td>{r.extra}</td>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ConfusionMatrix({ m, title, classLabels }: { m: Confusion | null; title: string; classLabels: { 0: string; 1: string } }) {
  if (!m) return <p className="na">Confusion matrix unavailable.</p>;
  return (
    <div className="table-wrap">
      <table className="confusion">
        <caption>
          {title}. Rows are true labels, columns are predictions, class order [0, 1].
        </caption>
        <thead>
          <tr>
            <td />
            <th scope="col">Predicted 0</th>
            <th scope="col">Predicted 1</th>
          </tr>
        </thead>
        <tbody>
          {([0, 1] as const).map((t) => (
            <tr key={t}>
              <th scope="row">
                True {t}
                <span className="muted small"> · {classLabels[t]}</span>
              </th>
              {([0, 1] as const).map((p) => (
                <td key={p} className={t === p ? "diag" : undefined}>
                  {fmtInt(m[t][p])}
                  <span className="sr-only">{t === p ? " (correct)" : " (incorrect)"}</span>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function KeyValues({ items }: { items: [ReactNode, ReactNode][] }) {
  return (
    <dl className="kv">
      {items.map(([k, v], i) => (
        <div key={i}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Collapsed list of the artifact files behind a view, with their staging status. */
export function Sources({ paths, note }: { paths: string[]; note?: string }) {
  const manifest = useManifest();
  return (
    <details className="sources">
      <summary>Source artifacts ({paths.length})</summary>
      {note && <p className="small muted">{note}</p>}
      <ul>
        {paths.map((p) => {
          const s = manifest.status === "ok" ? manifest.data.files[p]?.status ?? "not listed" : "unknown";
          return (
            <li key={p}>
              <code>results/{p}</code> <span className={`src-${s}`}>({s === "staged" ? "loaded" : s})</span>
            </li>
          );
        })}
      </ul>
    </details>
  );
}

export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: { value: T; label: string; disabled?: boolean }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="segmented" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          disabled={o.disabled}
          className={value === o.value ? "on" : undefined}
          onClick={() => onChange(o.value)}
          onKeyDown={(e) => {
            const enabled = options.filter((x) => !x.disabled);
            const i = enabled.findIndex((x) => x.value === value);
            if (e.key === "ArrowRight" || e.key === "ArrowDown") {
              e.preventDefault();
              onChange(enabled[(i + 1) % enabled.length].value);
            } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
              e.preventDefault();
              onChange(enabled[(i - 1 + enabled.length) % enabled.length].value);
            }
          }}
          tabIndex={value === o.value ? 0 : -1}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** A headline number. Pass null to show the unavailable state instead of a value. */
export function StatTile({
  label,
  value,
  sub,
  icon,
  tone = "default",
}: {
  label: string;
  value: ReactNode | null;
  sub?: ReactNode;
  icon?: string;
  tone?: "default" | "teal" | "warn";
}) {
  return (
    <div className={`stat stat-${tone}`}>
      <div className="stat-top">
        {icon && (
          <span className="stat-icon" aria-hidden="true">
            {icon}
          </span>
        )}
        <span className="stat-label">{label}</span>
      </div>
      <div className="stat-value">{value === null ? <span className="na">Unavailable</span> : value}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}
