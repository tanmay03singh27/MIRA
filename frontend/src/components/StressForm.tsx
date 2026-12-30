import { useId, useState, type FormEvent } from "react";
import type { StressFeature, StressValues } from "@/lib/api";
import { cn } from "@/lib/cn";
import { Button } from "./ui/button";

export type Draft = Record<string, string>;

export function checkDraft(features: StressFeature[], draft: Draft): { values: StressValues; errors: Record<string, string> } {
  const values: StressValues = {};
  const errors: Record<string, string> = {};
  for (const f of features) {
    const text = (draft[f.name] ?? "").trim();
    if (!text) {
      if (f.required) errors[f.name] = "Enter a value";
      continue;
    }
    const value = Number(text);
    if (!Number.isFinite(value) || value < f.low || value > f.high) errors[f.name] = `Enter a number from ${f.low} to ${f.high}`;
    else values[f.name] = value;
  }
  return { values, errors };
}

function Field({ feature: f, value, error, onChange }: { feature: StressFeature; value: string; error?: string; onChange: (value: string) => void }) {
  const id = useId();
  const step = f.high - f.low <= 6 ? 0.1 : 1;
  return (
    <div>
      <label htmlFor={id} className="flex justify-between gap-2"><span className="font-medium">{f.label}</span><span id={`${id}-range`} className="font-mono text-xs text-muted">{f.low}–{f.high} {f.unit}</span></label>
      <div className="mt-2 flex items-center gap-3">
        {f.required && <input type="range" aria-label={`${f.label} slider`} min={f.low} max={f.high} step={step} value={value || f.low} onChange={(e) => onChange(e.target.value)} className="h-6 min-w-0 flex-1" />}
        <input
          id={id} inputMode="decimal" autoComplete="off" value={value} placeholder={f.required ? "" : "average"} onChange={(e) => onChange(e.target.value)}
          aria-invalid={Boolean(error)} aria-describedby={`${id}-range ${error ? `${id}-error` : ""}`}
          className={cn("h-10 rounded-sm border border-control bg-bg px-3 font-mono placeholder:text-muted", f.required ? "w-20" : "w-full", error && "border-danger")}
        />
      </div>
      {error && <p id={`${id}-error`} className="mt-1 text-xs text-danger">{error}</p>}
    </div>
  );
}

export function StressForm({ features, submit, busy, onSubmit }: { features: StressFeature[]; submit: string; busy?: boolean; onSubmit: (values: StressValues) => void }) {
  const [draft, setDraft] = useState<Draft>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const optional = features.filter((f) => !f.required);
  const [open, setOpen] = useState(false);

  const send = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const checked = checkDraft(features, draft);
    setErrors(checked.errors);
    if (optional.some((f) => checked.errors[f.name])) setOpen(true);
    if (Object.keys(checked.errors).length === 0) return onSubmit(checked.values);
    const form = event.currentTarget;
    requestAnimationFrame(() => form.querySelector<HTMLElement>("[aria-invalid=true]")?.focus());
  };
  const field = (f: StressFeature) => (
    <Field key={f.name} feature={f} value={draft[f.name] ?? ""} error={errors[f.name]} onChange={(value) => {
      setDraft((d) => ({ ...d, [f.name]: value }));
      setErrors((all) => Object.fromEntries(Object.entries(all).filter(([name]) => name !== f.name)));
    }} />
  );

  return (
    <form noValidate onSubmit={send} className="space-y-6">
      <div className="space-y-5">{features.filter((f) => f.required).map(field)}</div>
      <details open={open} onToggle={(e) => setOpen(e.currentTarget.open)} className="rounded-sm border p-3">
        <summary className="cursor-pointer font-medium">More signals (optional)</summary>
        <p className="mt-2 text-muted">These barely change the result. Anything left empty is set to the training average, and the result lists it.</p>
        <div className="mt-4 grid gap-4 sm:grid-cols-2">{optional.map(field)}</div>
      </details>
      <Button type="submit" variant="primary" disabled={busy}>{busy ? "Calculating" : submit}</Button>
    </form>
  );
}
