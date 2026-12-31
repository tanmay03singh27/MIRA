import { useEffect, useRef, useState, type RefObject } from "react";
import type { Sample } from "@/components/SignalTimeline";
import { api, ApiError, type FacePrediction, type Thresholds } from "@/lib/api";
import { smooth, type Probabilities } from "@/lib/emotions";

const KEEP_SECONDS = 60;
const FRAME_SIDE = 640;

export type Live = { samples: Sample[]; seconds: number; smoothed: Probabilities | null; result: FacePrediction | null; noFace: boolean; error: Error | null };
const EMPTY: Live = { samples: [], seconds: 0, smoothed: null, result: null, noFace: false, error: null };

function grabFrame(video: HTMLVideoElement): Promise<Blob | null> {
  const scale = Math.min(1, FRAME_SIDE / Math.max(video.videoWidth, video.videoHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d")?.drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
}

/** Sends one frame at a time: the next is only taken after the last answer, so a slow server is never flooded. */
export function useLiveFace(video: RefObject<HTMLVideoElement | null>, running: boolean, rate: number, thresholds: Thresholds) {
  const [live, setLive] = useState<Live>(EMPTY);
  const lastFrame = useRef<Blob | null>(null); // the frame behind `result`, kept in memory only
  const { uncertain, disagreement } = thresholds;

  useEffect(() => {
    if (!running) return;
    const abort = new AbortController();
    const interval = 1000 / rate;
    const started = performance.now();
    const now = () => (performance.now() - started) / 1000;
    let timer = 0;
    let previous = 0;
    setLive(EMPTY);
    lastFrame.current = null;

    const add = (probabilities: Probabilities | null, change: (old: Live) => Partial<Live>) => {
      const end = now();
      const start = previous;
      previous = end;
      setLive((old) => ({
        ...old, seconds: end, error: null, ...change(old),
        samples: [...old.samples.filter((s) => s.end > end - KEEP_SECONDS), { start, end, probabilities }],
      }));
    };

    const step = async () => {
      const began = performance.now();
      let wait = interval;
      const element = video.current;
      if (element && element.videoWidth > 0) {
        const frame = await grabFrame(element);
        if (frame && !abort.signal.aborted) {
          try {
            const result = await api.face(frame, { uncertain, disagreement }, abort.signal);
            lastFrame.current = frame;
            add(result.probabilities, (old) => ({ result, noFace: false, smoothed: smooth(old.noFace ? null : old.smoothed, result.probabilities) }));
          } catch (error) {
            if (abort.signal.aborted) return;
            if (error instanceof ApiError && error.code === "no_face") add(null, () => ({ noFace: true }));
            else {
              setLive((old) => ({ ...old, error: error as Error }));
              wait = 5000; // offline or rate limited: keep trying, slowly
            }
          }
        }
      }
      if (!abort.signal.aborted) timer = window.setTimeout(step, Math.max(0, wait - (performance.now() - began)));
    };
    void step();
    return () => {
      abort.abort();
      window.clearTimeout(timer);
    };
  }, [video, running, rate, uncertain, disagreement]);

  return { live, lastFrame, reset: () => setLive(EMPTY) };
}
