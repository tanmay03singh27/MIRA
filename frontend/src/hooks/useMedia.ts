import { useCallback, useEffect, useRef, useState } from "react";

export type MediaState = "off" | "starting" | "on" | "denied" | "missing" | "busy" | "unsupported";

function reason(error: unknown): MediaState {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") return "denied";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "missing";
  return "busy";
}

/** Owns one camera or microphone stream. The device is always released on stop and on leaving the screen. */
export function useMedia(constraints: () => MediaStreamConstraints) {
  const [state, setState] = useState<MediaState>("off");
  const [stream, setStream] = useState<MediaStream | null>(null);
  const live = useRef<MediaStream | null>(null);
  const attempt = useRef(0);

  const release = useCallback(() => {
    attempt.current++; // a start still waiting for permission is now stale
    live.current?.getTracks().forEach((track) => track.stop());
    live.current = null;
  }, []);

  const stop = useCallback(() => {
    release();
    setStream(null);
    setState("off");
  }, [release]);

  const start = useCallback(async (): Promise<MediaStream | null> => {
    release();
    // navigator.mediaDevices only exists on https:// and localhost.
    if (!navigator.mediaDevices?.getUserMedia) {
      setState("unsupported");
      return null;
    }
    const mine = attempt.current;
    setState("starting");
    try {
      const next = await navigator.mediaDevices.getUserMedia(constraints());
      if (mine !== attempt.current) {
        next.getTracks().forEach((track) => track.stop());
        return null;
      }
      next.getTracks().forEach((track) => track.addEventListener("ended", stop)); // unplugged or revoked
      live.current = next;
      setStream(next);
      setState("on");
      return next;
    } catch (error) {
      if (mine === attempt.current) setState(reason(error));
      return null;
    }
  }, [constraints, release, stop]);

  useEffect(() => release, [release]);
  return { state, stream, start, stop };
}
