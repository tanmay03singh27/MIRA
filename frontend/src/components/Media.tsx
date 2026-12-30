import { Upload } from "lucide-react";
import { useRef, useState, type ReactNode } from "react";
import type { MediaState } from "@/hooks/useMedia";
import { ApiError } from "@/lib/api";
import { settings, updateSettings } from "@/lib/settings";
import { Button } from "./ui/button";
import { Dialog } from "./ui/dialog";
import { Empty } from "./ui/parts";

type Device = "camera" | "microphone";

/** Asks once in plain words before the browser's own prompt. Settings can withdraw it. */
export function useConsent(device: Device, onAllowed: () => void) {
  const [open, setOpen] = useState(false);
  const ask = () => (settings.get().consent[device] ? onAllowed() : setOpen(true));
  const allow = () => {
    updateSettings({ consent: { ...settings.get().consent, [device]: true } });
    setOpen(false);
    onAllowed();
  };
  const dialog = (
    <Dialog
      open={open} onClose={() => setOpen(false)} title={`Use your ${device}?`}
      description={<>
        <p>{device === "camera" ? "Frames are sent to the MIRA server about twice a second" : "Your recording is sent to the MIRA server"}, read by the model, and then discarded. Nothing is saved.</p>
        <p>The {device} turns off when you press stop or leave the screen. Only do this with the agreement of everyone {device === "camera" ? "in view" : "who can be heard"}.</p>
      </>}
    >
      <Button variant="ghost" onClick={() => setOpen(false)}>Not now</Button>
      <Button variant="primary" onClick={allow}>Allow {device}</Button>
    </Dialog>
  );
  return { ask, dialog };
}

export function DeviceProblem({ state, device, onRetry }: { state: MediaState; device: Device; onRetry: () => void }) {
  const text: Partial<Record<MediaState, [string, string]>> = {
    denied: [`${device === "camera" ? "Camera" : "Microphone"} access is blocked`, `Open the site settings from your browser's address bar, allow the ${device}, then try again. You can also upload a file.`],
    missing: [`No ${device} found`, `Connect a ${device}, or choose another one in Settings. You can also upload a file.`],
    busy: [`The ${device} could not start`, `Another app may be using it. Close that app and try again.`],
    unsupported: [`The ${device} is not available here`, "Browsers only allow it on https:// addresses and on localhost."],
  };
  const found = text[state];
  return found ? <Empty title={found[0]} action={<Button size="sm" onClick={onRetry}>Try again</Button>}>{found[1]}</Empty> : null;
}

export const OnAir = ({ children }: { children: ReactNode }) => (
  <span role="status" className="inline-flex items-center gap-2 rounded-full border border-danger/50 bg-surface px-3 py-1 text-xs font-medium text-danger">
    <span aria-hidden className="size-2 animate-pulse rounded-full bg-danger" />{children}
  </span>
);

export function FilePicker({ accept, maxBytes, label, onFile, onError }: { accept: string; maxBytes: number; label: string; onFile: (file: File) => void; onError: (error: Error) => void }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <input
        ref={input} type="file" accept={accept} className="sr-only" tabIndex={-1} aria-label={label}
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = ""; // choosing the same file again must still work
          if (!file) return;
          if (file.size > maxBytes) onError(new ApiError("too_large", `The limit is ${Math.round(maxBytes / 1024 / 1024)} MB.`));
          else onFile(file);
        }}
      />
      <Button onClick={() => input.current?.click()}><Upload aria-hidden />{label}</Button>
    </>
  );
}
