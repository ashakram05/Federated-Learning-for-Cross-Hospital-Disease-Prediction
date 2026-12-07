// Small SVG charts. Every chart here is paired with a table elsewhere on the
// page, and carries visible numbers, so no value is conveyed by color alone.
import { useId, useState } from "react";
import { fmtInt, fmtPct } from "../lib/format";

export interface Point {
  x: number;
  y: number | null;
}

/** Single-series line chart with labelled axes, a selected-x marker and a hover crosshair. */
export function LineChart({
  points,
  title,
  xLabel,
  yLabel,
  digits = 3,
  markX,
  markLabel,
  activeX,
  onSelectX,
}: {
  points: Point[];
  title: string;
  xLabel: string;
  yLabel: string;
  digits?: number;
  markX?: number | null;
  markLabel?: string;
  activeX?: number | null;
  onSelectX?: (x: number) => void;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const titleId = useId();
  const valid = points.filter((p): p is { x: number; y: number } => p.y !== null);
  if (valid.length === 0) return <p className="na">No recorded values to plot.</p>;

  const W = 520, H = 220, L = 58, R = 16, T = 16, B = 44;
  const xs = points.map((p) => p.x);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMin = Math.min(...valid.map((p) => p.y)), yMax = Math.max(...valid.map((p) => p.y));
  const pad = (yMax - yMin) * 0.15 || Math.abs(yMax) * 0.05 || 0.05;
  yMin -= pad;
  yMax += pad;
  const sx = (x: number) => (xMax === xMin ? L + (W - L - R) / 2 : L + ((x - xMin) / (xMax - xMin)) * (W - L - R));
  const sy = (y: number) => T + (1 - (y - yMin) / (yMax - yMin)) * (H - T - B);
  const yTicks = [0, 1, 2, 3, 4].map((i) => yMin + ((yMax - yMin) * i) / 4);
  const path = valid.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("");
  const shown = hover ?? activeX ?? null;
  const shownPoint = points.find((p) => p.x === shown);
  const band = points.length > 1 ? (W - L - R) / (points.length - 1) : W - L - R;

  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby={titleId} onMouseLeave={() => setHover(null)}>
        <title id={titleId}>
          {title}: {valid.map((p) => `${xLabel} ${p.x} ${p.y.toFixed(digits)}`).join(", ")}
        </title>
        {yTicks.map((t, i) => (
          <g key={i}>
            <line x1={L} x2={W - R} y1={sy(t)} y2={sy(t)} className="grid" />
            <text x={L - 8} y={sy(t) + 4} textAnchor="end" className="tick">
              {t.toFixed(digits)}
            </text>
          </g>
        ))}
        {points.map((p) => (
          <text key={p.x} x={sx(p.x)} y={H - B + 18} textAnchor="middle" className="tick">
            {p.x}
          </text>
        ))}
        <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" className="axis-label">
          {xLabel}
        </text>
        <text transform={`translate(14 ${(T + H - B) / 2}) rotate(-90)`} textAnchor="middle" className="axis-label">
          {yLabel}
        </text>
        {markX != null && points.some((p) => p.x === markX) && (
          <g>
            <line x1={sx(markX)} x2={sx(markX)} y1={T} y2={H - B} className="mark-line" />
            <text x={sx(markX) - 4} y={T + 10} textAnchor="end" className="mark-text">
              {markLabel}
            </text>
          </g>
        )}
        {shown != null && <line x1={sx(shown)} x2={sx(shown)} y1={T} y2={H - B} className="crosshair" />}
        <path d={path} className="series" />
        {valid.map((p) => (
          <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r={p.x === shown ? 5.5 : 4} className="dot" />
        ))}
        {points.map((p) => (
          <rect
            key={`hit-${p.x}`}
            x={sx(p.x) - band / 2}
            y={T}
            width={band}
            height={H - T - B}
            fill="transparent"
            onMouseEnter={() => setHover(p.x)}
            onClick={() => onSelectX?.(p.x)}
            style={{ cursor: onSelectX ? "pointer" : undefined }}
          />
        ))}
      </svg>
      <figcaption className="chart-caption">
        <span>{title}</span>
        <span className="chart-readout" aria-live="polite">
          {shownPoint ? (
            <>
              {xLabel} {shownPoint.x}: <strong>{shownPoint.y === null ? "unavailable" : shownPoint.y.toFixed(digits)}</strong>
            </>
          ) : (
            "Hover a point for its value"
          )}
        </span>
      </figcaption>
    </figure>
  );
}

/** Two-class stacked bar for one hospital, with counts and percentages as visible text. */
export function ClassBar({
  counts,
  label,
  emphasis = false,
  classNames,
}: {
  counts: { 0: number; 1: number };
  label: string;
  emphasis?: boolean;
  classNames: { 0: string; 1: string };
}) {
  const total = counts[0] + counts[1];
  const p0 = total ? (counts[0] / total) * 100 : 0;
  return (
    <div className={`classbar ${emphasis ? "emphasis" : ""}`}>
      <div className="classbar-head">
        <span className="classbar-label">{label}</span>
        <span className="muted small">{fmtInt(total)} training rows</span>
      </div>
      <div className="classbar-track" aria-hidden="true">
        {counts[0] > 0 && <span className="seg seg0" style={{ width: `${p0}%` }} title={`Class 0 · ${classNames[0]}: ${fmtInt(counts[0])}`} />}
        {counts[1] > 0 && <span className="seg seg1" style={{ width: `${100 - p0}%` }} title={`Class 1 · ${classNames[1]}: ${fmtInt(counts[1])}`} />}
      </div>
      <div className="classbar-values">
        <span>
          <i className="swatch swatch0" aria-hidden="true" /> Class 0: <strong>{fmtInt(counts[0])}</strong> ({fmtPct(counts[0], total)})
        </span>
        <span>
          <i className="swatch swatch1" aria-hidden="true" /> Class 1: <strong>{fmtInt(counts[1])}</strong> ({fmtPct(counts[1], total)})
        </span>
      </div>
    </div>
  );
}

export function ClassLegend({ classNames }: { classNames: { 0: string; 1: string } }) {
  return (
    <div className="legend" aria-label="Class legend">
      <span>
        <i className="swatch swatch0" aria-hidden="true" /> Class 0 · {classNames[0]}
      </span>
      <span>
        <i className="swatch swatch1" aria-hidden="true" /> Class 1 · {classNames[1]}
      </span>
    </div>
  );
}
