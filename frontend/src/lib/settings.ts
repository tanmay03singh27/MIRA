import type { Thresholds } from "./api";
import { createStore } from "./store";

export type Settings = {
  theme: "dark" | "light"; cameraId: string; micId: string; liveRate: number;
  thresholds: Thresholds; consent: { camera: boolean; microphone: boolean };
};
export const DEFAULTS: Settings = {
  theme: "dark", cameraId: "", micId: "", liveRate: 2,
  thresholds: { uncertain: null, disagreement: null }, consent: { camera: false, microphone: false },
};
export const settings = createStore<Settings>("mira.settings", DEFAULTS, (raw) => ({ ...DEFAULTS, ...(raw as Partial<Settings>) }));
export const updateSettings = (change: Partial<Settings>) => settings.set({ ...settings.get(), ...change });

export function applyTheme() {
  document.documentElement.dataset.theme = settings.get().theme;
}
