export const EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"] as const;
export type Emotion = (typeof EMOTIONS)[number];
export type Probabilities = Record<Emotion, number>;

/** The voice model's own eight names, for picking a colour. */
const ALIASES: Record<string, Emotion> = { calm: "neutral", fearful: "fear", surprised: "surprise" };

export function emotionColor(label: string): string {
  const known = ALIASES[label] ?? label;
  return (EMOTIONS as readonly string[]).includes(known) ? `var(--e-${known})` : "var(--muted)";
}

export const title = (label: string) => label.charAt(0).toUpperCase() + label.slice(1).replaceAll("_", " ").toLowerCase();
export const percent = (value: number, digits = 0) => `${(value * 100).toFixed(digits)}%`;

export function topEmotion(p: Probabilities): Emotion {
  return EMOTIONS.reduce((best, e) => (p[e] > p[best] ? e : best), EMOTIONS[0]);
}

/** Exponential smoothing: steadies the live reading without hiding real changes for long. */
export function smooth(previous: Probabilities | null, next: Probabilities, alpha = 0.4): Probabilities {
  if (!previous) return next;
  return Object.fromEntries(EMOTIONS.map((e) => [e, previous[e] + alpha * (next[e] - previous[e])])) as Probabilities;
}
