// Federated workflow diagram: a server and three simulated hospitals.
// "loop" animates the whole cycle (Overview); the other phases show one
// step of the Training Monitor preview. Motion is skipped when the viewer
// prefers reduced motion; the text description and labels carry the meaning.
import { useEffect, useId, useState } from "react";
import { HOSPITALS, type Hospital } from "../lib/parse";

export type FlowPhase = "loop" | "idle" | "sent" | "training" | "received" | "aggregate";

function usePrefersReducedMotion() {
  const [reduced, setReduced] = useState(() => typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return;
    const on = () => setReduced(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduced;
}

const X: Record<Hospital, number> = { A: 110, B: 350, C: 590 };
const SERVER = { x: 350, y: 58 };
const HOSP_Y = 236;

export function FlowDiagram({
  phase = "loop",
  active = HOSPITALS,
  receivedFrom = [],
  blocked = null,
  caption = true,
  rowsByHospital,
}: {
  phase?: FlowPhase;
  active?: Hospital[];
  receivedFrom?: Hospital[];
  blocked?: Hospital | null;
  caption?: boolean;
  rowsByHospital?: Partial<Record<Hospital, string>>;
}) {
  const reduced = usePrefersReducedMotion();
  const uid = useId().replace(/:/g, "");
  const animate = !reduced;
  const downPath = (h: Hospital) => `M${SERVER.x + (X[h] - SERVER.x) * 0.32 - 12},98 L${X[h] - 12},${HOSP_Y - 26}`;
  const upPath = (h: Hospital) => `M${X[h] + 12},${HOSP_Y - 26} L${SERVER.x + (X[h] - SERVER.x) * 0.32 + 12},98`;

  const downOn = (h: Hospital) => active.includes(h) && (phase === "loop" || phase === "sent");
  const upOn = (h: Hospital) => active.includes(h) && h !== blocked && (phase === "loop" || (phase === "received" && receivedFrom.includes(h)) || phase === "aggregate");
  const training = (h: Hospital) => active.includes(h) && (phase === "training" || (phase === "loop"));

  return (
    <figure className={`flow ${phase === "loop" ? "flow-hero" : "flow-compact"}`}>
      <svg viewBox="0 0 700 330" role="img" aria-labelledby={`${uid}-t ${uid}-d`}>
        <title id={`${uid}-t`}>Federated learning workflow</title>
        <desc id={`${uid}-d`}>
          A central Flower FedAvg server sends the global model to simulated Hospitals A, B and C. Each hospital trains locally on its own
          training rows and sends a model update back. The server averages the updates, weighted by each hospital's sample count. Raw rows never
          leave the hospitals.
        </desc>
        <defs>
          <marker id={`${uid}-ad`} viewBox="0 0 10 10" refX="6" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" className="arrow-head" />
          </marker>
          <marker id={`${uid}-au`} viewBox="0 0 10 10" refX="6" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" className="arrow-head up" />
          </marker>
          <radialGradient id={`${uid}-glow`}>
            <stop offset="0%" stopColor="#0e7c74" stopOpacity="0.35" />
            <stop offset="100%" stopColor="#0e7c74" stopOpacity="0" />
          </radialGradient>
        </defs>

        {/* Server */}
        <g className={`node server ${phase === "aggregate" || phase === "loop" ? "busy" : ""}`}>
          {(phase === "aggregate" || phase === "loop") && animate && (
            <circle cx={SERVER.x} cy={SERVER.y} r="70" fill={`url(#${uid}-glow)`}>
              <animate attributeName="r" values="58;86;58" dur="2.4s" repeatCount="indefinite" />
              <animate attributeName="opacity" values="0.9;0.2;0.9" dur="2.4s" repeatCount="indefinite" />
            </circle>
          )}
          <rect x="196" y="18" width="308" height="80" rx="16" />
          <text x="350" y="50" textAnchor="middle" className="node-title">
            Central server
          </text>
          <text x="350" y="74" textAnchor="middle" className="node-sub">
            {phase === "aggregate" ? "Averaging updates (FedAvg)…" : "Flower FedAvg · weighted by sample count"}
          </text>
        </g>

        {HOSPITALS.map((h, i) => {
          const on = active.includes(h);
          const isBlocked = blocked === h;
          return (
            <g key={h} className={on ? "" : "inactive"}>
              <path d={downPath(h)} className={`edge down ${downOn(h) ? "lit" : ""}`} markerEnd={`url(#${uid}-ad)`} />
              <path d={upPath(h)} className={`edge up ${upOn(h) ? "lit" : ""} ${isBlocked ? "blocked" : ""}`} markerEnd={`url(#${uid}-au)`} />
              {animate && downOn(h) && (
                <circle r="6" className="packet down">
                  <animateMotion dur="2.6s" repeatCount="indefinite" begin={`${i * 0.25}s`} path={downPath(h)} />
                </circle>
              )}
              {animate && upOn(h) && (
                <circle r="6" className="packet up">
                  <animateMotion dur="2.6s" repeatCount="indefinite" begin={`${phase === "loop" ? 1.3 + i * 0.25 : i * 0.2}s`} path={upPath(h)} />
                </circle>
              )}
              <g className={`node hospital ${training(h) ? "training" : ""} ${isBlocked ? "blocked" : ""}`}>
                <rect x={X[h] - 94} y={HOSP_Y - 22} width={188} height={98} rx="16" />
                {training(h) && animate && (
                  <rect x={X[h] - 94} y={HOSP_Y - 22} width={188} height={98} rx="16" className="train-ring">
                    <animate attributeName="stroke-opacity" values="1;0.15;1" dur="1.6s" repeatCount="indefinite" />
                  </rect>
                )}
                <text x={X[h]} y={HOSP_Y + 8} textAnchor="middle" className="node-title">
                  {isBlocked ? "! " : ""}Hospital {h}
                </text>
                <text x={X[h]} y={HOSP_Y + 30} textAnchor="middle" className="node-sub">
                  {!on ? "Not in this experiment" : isBlocked ? "No update received" : training(h) && phase !== "loop" ? "Training locally…" : rowsByHospital?.[h] ?? "Simulated client"}
                </text>
                <text x={X[h]} y={HOSP_Y + 50} textAnchor="middle" className="node-sub faint">
                  Rows stay here
                </text>
              </g>
            </g>
          );
        })}
        <text x="168" y="140" textAnchor="end" className="edge-label">
          global model ↓
        </text>
        <text x="532" y="140" className="edge-label up">
          ↑ model update
        </text>
      </svg>
      {caption && (
        <figcaption className="flow-legend">
          <span>
            <i className="line-key down" aria-hidden="true" /> Global model to hospitals (solid)
          </span>
          <span>
            <i className="line-key up" aria-hidden="true" /> Model update to server (dashed)
          </span>
        </figcaption>
      )}
    </figure>
  );
}
