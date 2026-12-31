import { useSyncExternalStore } from "react";

/** A value kept in localStorage, shared by every component and by other tabs. */
export function createStore<T>(key: string, initial: T, revive: (raw: unknown) => T) {
  const read = (): T => {
    try {
      const raw = localStorage.getItem(key);
      return raw === null ? initial : revive(JSON.parse(raw));
    } catch {
      return initial; // blocked storage or damaged data must not stop the app
    }
  };
  let value = read();
  const listeners = new Set<() => void>();
  const notify = () => listeners.forEach((listener) => listener());
  window.addEventListener("storage", (event) => {
    if (event.key === key || event.key === null) {
      value = read();
      notify();
    }
  });
  const set = (next: T) => {
    value = next;
    try {
      localStorage.setItem(key, JSON.stringify(next));
    } catch {
      /* private mode: keep the value for this visit only */
    }
    notify();
  };
  const subscribe = (listener: () => void) => {
    listeners.add(listener);
    return () => listeners.delete(listener);
  };
  return { get: () => value, set, use: () => useSyncExternalStore(subscribe, () => value) };
}
