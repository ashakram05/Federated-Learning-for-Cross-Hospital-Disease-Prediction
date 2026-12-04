import { useState } from "react";
import { PageHead } from "../components/Shell";
import { Badge, Card, KeyValues, Notice } from "../components/ui";
import { HOSPITALS, type Hospital } from "../lib/parse";
import { useApp, type ExperimentConfig } from "../lib/state";
import { TASKS, TASK_IDS, type TaskId } from "../lib/tasks";

interface Draft {
  task: TaskId;
  hospitals: Hospital[];
  rounds: string;
  localEpochs: string;
}

const MAX_ROUNDS = 100;
const MAX_EPOCHS = 20;

export function validate(d: Draft): Partial<Record<"hospitals" | "rounds" | "localEpochs", string>> {
  const errors: Partial<Record<"hospitals" | "rounds" | "localEpochs", string>> = {};
  if (d.hospitals.length < 2) errors.hospitals = "Select at least two hospitals. Federated averaging needs more than one client.";
  const whole = (s: string, max: number, name: string) => {
    if (!/^\d+$/.test(s.trim())) return `${name} must be a whole number.`;
    const n = Number(s);
    if (n < 1) return `${name} must be at least 1.`;
    if (n > max) return `${name} can be at most ${max} in this preview.`;
    return undefined;
  };
  const r = whole(d.rounds, MAX_ROUNDS, "Rounds");
  if (r) errors.rounds = r;
  const e = whole(d.localEpochs, MAX_EPOCHS, "Local epochs");
  if (e) errors.localEpochs = e;
  return errors;
}

export function Setup() {
  const { task, config, setConfig, go } = useApp();
  const [draft, setDraft] = useState<Draft>(() =>
    config
      ? { task, hospitals: config.hospitals, rounds: String(config.rounds), localEpochs: String(config.localEpochs) }
      : { task, hospitals: [...HOSPITALS], rounds: "3", localEpochs: "1" },
  );
  const [step, setStep] = useState<"edit" | "review">("edit");
  const [submitted, setSubmitted] = useState(false);
  const errors = validate(draft);
  const invalid = Object.keys(errors).length > 0;
  const showErr = (k: keyof typeof errors) => submitted && errors[k];

  const toggle = (h: Hospital) =>
    setDraft((d) => ({ ...d, hospitals: d.hospitals.includes(h) ? d.hospitals.filter((x) => x !== h) : [...d.hospitals, h].sort() }));

  const finalConfig = (): ExperimentConfig => ({
    task: draft.task,
    hospitals: draft.hospitals,
    rounds: Number(draft.rounds),
    localEpochs: Number(draft.localEpochs),
  });

  return (
    <>
      <PageHead
        eyebrow="Coordinator workspace"
        title="Experiment Setup"
        lead="Choose a task, the participating simulated hospitals and the training budget, then preview how the rounds would run."
      />
      <Notice kind="info" title="Prototype preview.">
        This form does not start training or write any research artifact. Preview Training opens the monitor in simulated mode with these
        choices.
      </Notice>

      {step === "edit" ? (
        <Card title="1. Configure" badge={<Badge kind="preview" />}>
          <form
            className="form"
            noValidate
            onSubmit={(e) => {
              e.preventDefault();
              setSubmitted(true);
              if (!invalid) setStep("review");
            }}
          >
            <div className="field">
              <label htmlFor="setup-task">Disease task</label>
              <select id="setup-task" value={draft.task} onChange={(e) => setDraft({ ...draft, task: e.target.value as TaskId })}>
                {TASK_IDS.map((t) => (
                  <option key={t} value={t}>
                    {TASKS[t].label} ({TASKS[t].features} features)
                  </option>
                ))}
              </select>
            </div>

            <fieldset className="field" aria-describedby={showErr("hospitals") ? "err-hospitals" : undefined}>
              <legend>Participating hospitals</legend>
              <div className="checks">
                {HOSPITALS.map((h) => (
                  <label key={h} className="check">
                    <input type="checkbox" checked={draft.hospitals.includes(h)} onChange={() => toggle(h)} /> Hospital {h}
                  </label>
                ))}
              </div>
              {showErr("hospitals") && (
                <p className="field-error" id="err-hospitals">
                  ✕ {errors.hospitals}
                </p>
              )}
            </fieldset>

            <div className="field-row">
              <div className="field">
                <label htmlFor="setup-rounds">Communication rounds</label>
                <input
                  id="setup-rounds"
                  inputMode="numeric"
                  value={draft.rounds}
                  aria-invalid={!!showErr("rounds")}
                  aria-describedby="hint-rounds err-rounds"
                  onChange={(e) => setDraft({ ...draft, rounds: e.target.value })}
                />
                <p className="hint" id="hint-rounds">
                  Whole number, 1–{MAX_ROUNDS}.
                </p>
                {showErr("rounds") && (
                  <p className="field-error" id="err-rounds">
                    ✕ {errors.rounds}
                  </p>
                )}
              </div>
              <div className="field">
                <label htmlFor="setup-epochs">Local epochs per round</label>
                <input
                  id="setup-epochs"
                  inputMode="numeric"
                  value={draft.localEpochs}
                  aria-invalid={!!showErr("localEpochs")}
                  aria-describedby="hint-epochs err-epochs"
                  onChange={(e) => setDraft({ ...draft, localEpochs: e.target.value })}
                />
                <p className="hint" id="hint-epochs">
                  Whole number, 1–{MAX_EPOCHS}.
                </p>
                {showErr("localEpochs") && (
                  <p className="field-error" id="err-epochs">
                    ✕ {errors.localEpochs}
                  </p>
                )}
              </div>
            </div>
            <div className="form-actions">
              <button type="submit" className="btn primary">
                Review configuration →
              </button>
            </div>
            {submitted && invalid && (
              <p className="field-error" role="alert">
                Fix the highlighted fields to continue.
              </p>
            )}
          </form>
        </Card>
      ) : (
        <Card title="2. Review" badge={<Badge kind="preview" />}>
          <KeyValues
            items={[
              ["Task", `${TASKS[draft.task].label} (${TASKS[draft.task].features} features)`],
              ["Hospitals", draft.hospitals.map((h) => `Hospital ${h}`).join(", ")],
              ["Communication rounds", draft.rounds],
              ["Local epochs per round", draft.localEpochs],
              ["Aggregation", "FedAvg, weighted by client sample count"],
              ["Model", "Shared FNN: Dense 64 → Dense 32 (ReLU, dropout 0.3), sigmoid output"],
            ]}
          />
          <p className="small muted">The preview steps through the workflow only. It generates no loss, accuracy or other metrics.</p>
          <div className="form-actions">
            <button type="button" className="btn" onClick={() => setStep("edit")}>
              ← Edit
            </button>
            <button
              type="button"
              className="btn primary"
              onClick={() => {
                const c = finalConfig();
                setConfig(c);
                go("monitor", { mode: "preview", task: c.task, run: null });
              }}
            >
              ▶ Preview Training
            </button>
          </div>
        </Card>
      )}
    </>
  );
}
