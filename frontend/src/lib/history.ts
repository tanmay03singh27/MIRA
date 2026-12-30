import type { Fused, StressPrediction } from "./api";
import type { Probabilities } from "./emotions";
import { createStore } from "./store";

export type Kind = "face" | "voice" | "stress" | "combined";
/** Results only. Photos, frames and recordings are never stored. */
export type Entry = {
  id: string; at: string; kind: Kind; label: string; confidence: number;
  probabilities: Record<string, number>; emotions: Probabilities | null; note: string;
};
const LIMIT = 500;

export const history = createStore<Entry[]>("mira.history", [], (raw) => (Array.isArray(raw) ? (raw as Entry[]) : []));

export function remember(entry: Omit<Entry, "id" | "at">) {
  history.set([{ ...entry, id: crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`, at: new Date().toISOString() }, ...history.get()].slice(0, LIMIT));
}

export const rememberStress = (r: StressPrediction) =>
  remember({ kind: "stress", label: r.label, confidence: r.confidence, probabilities: r.probabilities, emotions: null, note: `${r.filled.length} values filled in` });
export const rememberCombined = (r: Fused) =>
  remember({
    kind: "combined", label: r.label, confidence: r.confidence, probabilities: r.probabilities, emotions: r.probabilities,
    note: r.signals_disagree ? "signals disagree" : r.status,
  });

export function toCsv(entries: Entry[]): string {
  const cell = (value: string | number) => `"${String(value).replaceAll('"', '""')}"`;
  const names = [...new Set(entries.flatMap((e) => Object.keys(e.probabilities)))].sort();
  const rows = entries.map((e) => [e.at, e.kind, e.label, e.confidence, e.note, ...names.map((n) => e.probabilities[n] ?? "")]);
  return [["time", "type", "label", "confidence", "note", ...names.map((n) => `p_${n}`)], ...rows].map((r) => r.map(cell).join(",")).join("\r\n");
}
