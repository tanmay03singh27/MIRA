import type { Probabilities } from "./emotions";

export type Warn = { code: string; message: string };
export type Box = { x: number; y: number; width: number; height: number };
type Prediction = {
  label: string; top_label: string; confidence: number; model_version: string; warnings: Warn[]; latency_ms: number;
};
export type FacePrediction = Prediction & {
  probabilities: Probabilities; face: Box; crop: Box; face_count: number; other_faces: Box[]; image_width: number; image_height: number;
};
export type VoiceWindow = { start: number; end: number; silent: boolean; probabilities: Probabilities | null };
export type VoicePrediction = Prediction & {
  probabilities: Record<string, number>; shared_probabilities: Probabilities; duration_seconds: number; windows: VoiceWindow[];
};
export type Contribution = { feature: string; value: number; filled: boolean; contribution: number };
export type StressPrediction = Prediction & {
  probabilities: Record<string, number>; contributions: Contribution[]; intercept: number; filled: { feature: string; value: number }[];
};
export type Fused = {
  label: string; top_label: string; confidence: number; probabilities: Probabilities;
  signals: Partial<Record<"face" | "voice", { weight: number; reliability: number; certainty: number }>>;
  single_signal: boolean; disagreement: number | null; signals_disagree: boolean; validated: boolean; status: string;
};
export type CombinedPrediction = {
  emotion: Fused | null; face: FacePrediction | null; voice: VoicePrediction | null; stress: StressPrediction | null;
  errors: { signal: string; code: string; message: string }[]; warnings: Warn[]; latency_ms: number;
};
export type Explanation = { label: string; heatmap: number[][]; crop: Box; note: string };
export type ModelStatus = { id: string; name: string; version: string; status: string; message: string };
export type Health = { status: "ok" | "degraded"; models: ModelStatus[] };
export type StressFeature = { name: string; label: string; low: number; high: number; unit: string; required: boolean };
export type Metrics = {
  model: string; version: string; status: "held_out" | "reported_not_reproduced"; dataset: string; split: string; source: string;
  metrics: Record<string, number>; notes: string[];
  per_class?: Record<string, { precision: number; recall: number; f1: number; support: number }>;
  confusion_matrix?: { labels: string[]; matrix: number[][] };
  curves?: Record<string, number>[];
};
export type ModelInfo = ModelStatus & { architecture: string; input: string; labels: string[]; training_data: string };
export type ModelsInfo = {
  models: ModelInfo[]; metrics: Metrics[]; stress_features: StressFeature[];
  limits: { image_bytes: number; audio_bytes: number; audio_seconds: number; min_audio_seconds: number };
  thresholds: { uncertain: number; disagreement: number };
};
export type StressValues = Record<string, number>;
export type Thresholds = { uncertain: number | null; disagreement: number | null };

export class ApiError extends Error {
  constructor(readonly code: string, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/v1${path}`, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("offline", "The MIRA server cannot be reached. Check that it is running, then try again.");
  }
  const body: unknown = await response.json().catch(() => null);
  if (response.ok && body !== null) return body as T;
  const { code, message } = (body ?? {}) as Partial<Warn>;
  // A proxy in front of a stopped server answers with an empty 5xx.
  if (!code) throw new ApiError("offline", `The MIRA server gave no usable answer (HTTP ${response.status}).`);
  throw new ApiError(code, message ?? "The request failed.");
}

function form(fields: Record<string, Blob | string | number | null | undefined>): RequestInit {
  const data = new FormData();
  for (const [key, value] of Object.entries(fields)) {
    if (value instanceof Blob) data.append(key, value, key); // never send the user's file name
    else if (value !== null && value !== undefined) data.append(key, String(value));
  }
  return { method: "POST", body: data };
}

export const api = {
  health: () => request<Health>("/health"),
  models: () => request<ModelsInfo>("/models"),
  face: (image: Blob, t: Thresholds, signal?: AbortSignal) =>
    request<FacePrediction>("/predict/face", { ...form({ image, uncertain_threshold: t.uncertain }), signal }),
  explainFace: (image: Blob, label: string) => request<Explanation>("/explain/face", form({ image, label })),
  voice: (audio: Blob, t: Thresholds) => request<VoicePrediction>("/predict/voice", form({ audio, uncertain_threshold: t.uncertain })),
  stress: (values: StressValues) =>
    request<StressPrediction>("/predict/stress", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(values) }),
  combined: (image: Blob | null, audio: Blob | null, stress: StressValues | null, t: Thresholds) =>
    request<CombinedPrediction>("/predict/combined", form({
      image, audio, stress: stress && JSON.stringify(stress), uncertain_threshold: t.uncertain, disagreement_threshold: t.disagreement,
    })),
};
