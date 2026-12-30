import { Phone } from "lucide-react";
import type { ReactNode } from "react";
import type { StressFeature, StressPrediction, Warn } from "@/lib/api";
import { cn } from "@/lib/cn";
import { emotionColor, percent, title } from "@/lib/emotions";
import { Notice } from "./ui/parts";

export function Reading({ label, topLabel, confidence, children }: { label: string; topLabel: string; confidence: number; children?: ReactNode }) {
  const uncertain = label === "uncertain";
  return (
    <div data-testid="reading">
      <p className="text-xs text-muted">{uncertain ? "No clear result" : "Model reading"}</p>
      <p className="mt-1 flex flex-wrap items-baseline gap-x-3">
        <span className="text-2xl font-semibold tracking-tight">{title(label)}</span>
        <span className="font-mono text-lg text-muted tabular-nums">{percent(confidence)}</span>
      </p>
      {uncertain && <p className="mt-1 text-muted">The strongest score was {topLabel.replaceAll("_", " ").toLowerCase()}, but it is below the threshold.</p>}
      {children}
    </div>
  );
}

export function ProbabilityBars({ probabilities, color = emotionColor }: { probabilities: Record<string, number>; color?: (label: string) => string }) {
  return (
    <ul className="space-y-2" aria-label="All probabilities">
      {Object.entries(probabilities).map(([label, value]) => (
        <li key={label} className="grid grid-cols-[112px_minmax(0,1fr)_48px] items-center gap-3">
          <span className="text-muted">{title(label)}</span>
          <span aria-hidden className="h-2 rounded-full bg-raised"><span className="block h-full rounded-full transition-[width] duration-200" style={{ width: percent(value, 1), background: color(label) }} /></span>
          <span className="text-right font-mono text-xs tabular-nums">{percent(value, 1)}</span>
        </li>
      ))}
    </ul>
  );
}

export function Warnings({ items }: { items: Warn[] }) {
  if (!items.length) return null;
  return <div className="space-y-2">{items.map((w) => <Notice key={w.code + w.message}>{w.message}</Notice>)}</div>;
}

export const Meta = ({ version, latency }: { version: string; latency: number }) => (
  <p className="font-mono text-xs text-muted">{version} · {latency.toFixed(0)} ms</p>
);

/** Numbers checked December 2026: pib.gov.in (Tele-MANAS) and dghs.mohfw.gov.in. */
export function Support() {
  return (
    <aside aria-label="Support" className="rounded-sm border border-accent/40 bg-raised p-4">
      <p className="flex items-center gap-2 font-medium"><Phone aria-hidden className="size-4 text-accent" />Talking to someone can help</p>
      <p className="mt-1 text-muted">This number is only a model's output. If things have felt heavy lately, free and confidential support is available in India at any hour.</p>
      <ul className="mt-3 space-y-1">
        <li>Tele-MANAS (government helpline): <a className="font-medium text-accent underline" href="tel:14416">14416</a> or <a className="font-medium text-accent underline" href="tel:18008914416">1800-891-4416</a></li>
        <li>In an emergency: <a className="font-medium text-accent underline" href="tel:112">112</a></li>
      </ul>
    </aside>
  );
}

export function StressResult({ result, features }: { result: StressPrediction; features: StressFeature[] }) {
  const name = (id: string) => features.find((f) => f.name === id)?.label ?? id;
  const given = result.contributions.filter((c) => !c.filled);
  const widest = Math.max(...given.map((c) => Math.abs(c.contribution)), 1e-9);
  return (
    <div className="space-y-6">
      <Reading label={result.label} topLabel={result.top_label} confidence={result.confidence} />
      {(result.label === "Moderate_Stress" || result.label === "Severe_Stress") && <Support />}
      <ProbabilityBars probabilities={result.probabilities} color={() => "var(--accent)"} />
      <div>
        <h3 className="font-medium">What moved this result</h3>
        <p className="mt-1 text-muted">Bars to the right push towards “{title(result.top_label)}”, bars to the left push away. This shows what influenced the model, not whether it is right.</p>
        <ul className="mt-3 space-y-2">
          {given.map((c) => (
            <li key={c.feature} className="grid grid-cols-[112px_minmax(0,1fr)_48px] items-center gap-3">
              <span className="text-muted">{name(c.feature)}</span>
              <span aria-hidden className="relative h-2 bg-raised">
                <span className="absolute inset-y-0 left-1/2 w-px bg-control" />
                <span className={cn("absolute inset-y-0", c.contribution < 0 ? "right-1/2 rounded-l-full bg-control" : "left-1/2 rounded-r-full bg-accent")} style={{ width: `${(Math.abs(c.contribution) / widest) * 50}%` }} />
              </span>
              <span className="text-right font-mono text-xs tabular-nums">{c.contribution > 0 ? "+" : ""}{c.contribution.toFixed(2)}</span>
            </li>
          ))}
        </ul>
      </div>
      {result.filled.length > 0 && (
        <details className="rounded-sm border p-3">
          <summary className="cursor-pointer font-medium">{result.filled.length} values filled in with the training average</summary>
          <ul className="mt-3 grid gap-x-6 gap-y-1 sm:grid-cols-2">
            {result.filled.map((f) => <li key={f.feature} className="flex justify-between gap-2 text-muted"><span>{name(f.feature)}</span><span className="font-mono tabular-nums">{f.value.toFixed(2)}</span></li>)}
          </ul>
        </details>
      )}
      <Warnings items={result.warnings.filter((w) => w.code !== "filled_values")} />
      <Meta version={result.model_version} latency={result.latency_ms} />
    </div>
  );
}
