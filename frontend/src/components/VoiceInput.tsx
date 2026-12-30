import { Mic, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { useMedia } from "@/hooks/useMedia";
import { useModels } from "@/hooks/queries";
import { decode, peaks, toWav16k } from "@/lib/audio";
import { settings } from "@/lib/settings";
import { useObjectUrl } from "./FaceStage";
import { DeviceProblem, FilePicker, OnAir, useConsent } from "./Media";
import { Button } from "./ui/button";
import { ErrorState } from "./ui/parts";

const BARS = 120;

function Level({ stream }: { stream: MediaStream }) {
  const bar = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const context = new AudioContext();
    const analyser = context.createAnalyser();
    context.createMediaStreamSource(stream).connect(analyser);
    const data = new Float32Array(analyser.fftSize);
    let frame = 0;
    const draw = () => {
      analyser.getFloatTimeDomainData(data);
      const level = Math.min(1, Math.sqrt(data.reduce((sum, v) => sum + v * v, 0) / data.length) * 6);
      if (bar.current) bar.current.style.transform = `scaleX(${level})`;
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => {
      cancelAnimationFrame(frame);
      void context.close();
    };
  }, [stream]);
  return <span role="img" aria-label="Microphone level" className="block h-2 overflow-hidden rounded-full bg-raised"><span ref={bar} className="block h-full origin-left scale-x-0 bg-accent" /></span>;
}

export function Player({ audio }: { audio: Blob }) {
  const url = useObjectUrl(audio);
  const [bars, setBars] = useState<number[] | null>(null);
  const [progress, setProgress] = useState(0);
  useEffect(() => {
    let current = true;
    setBars(null);
    decode(audio).then((buffer) => current && setBars(peaks(buffer.getChannelData(0), BARS)), () => current && setBars([]));
    return () => void (current = false);
  }, [audio]);
  return (
    <div className="space-y-3">
      {bars === null ? <div className="h-16 animate-pulse rounded-sm bg-raised" /> : bars.length > 0 && (
        <svg role="img" aria-label="Waveform of the clip" viewBox={`0 0 ${BARS} 64`} preserveAspectRatio="none" className="h-16 w-full rounded-sm bg-raised">
          {bars.map((p, i) => <rect key={i} x={i + 0.2} width={0.6} y={32 - p * 28} height={Math.max(1, p * 56)} fill={i / BARS <= progress ? "var(--accent)" : "var(--control)"} />)}
        </svg>
      )}
      {url && <audio controls src={url} aria-label="Play the clip" className="h-10 w-full" onTimeUpdate={(e) => setProgress(e.currentTarget.duration ? e.currentTarget.currentTime / e.currentTarget.duration : 0)} />}
    </div>
  );
}

/** Record or upload. Hands back WAV for recordings and the original file for uploads. */
export function VoiceInput({ onAudio, disabled }: { onAudio: (audio: Blob) => void; disabled?: boolean }) {
  const limits = useModels().data?.limits;
  const maxSeconds = limits?.audio_seconds ?? 60;
  const constraints = useCallback((): MediaStreamConstraints => {
    const id = settings.get().micId;
    // Processing meant for calls would change the voice features, so ask for the plain signal.
    return { audio: { ...(id && { deviceId: { exact: id } }), echoCancellation: false, noiseSuppression: false, autoGainControl: false } };
  }, []);
  const mic = useMedia(constraints);
  const recorder = useRef<MediaRecorder | null>(null);
  const [seconds, setSeconds] = useState(0);
  const [converting, setConverting] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => void (mounted.current = false);
  }, []);

  const finish = useCallback(() => {
    if (recorder.current?.state === "recording") recorder.current.stop();
  }, []);

  const record = async () => {
    setError(null);
    const stream = await mic.start();
    if (!stream) return;
    const chunks: Blob[] = [];
    const next = new MediaRecorder(stream);
    recorder.current = next;
    next.ondataavailable = (event) => chunks.push(event.data);
    next.onstop = async () => {
      mic.stop();
      if (!mounted.current) return; // left the screen: drop the recording
      setConverting(true);
      try {
        const wav = await toWav16k(new Blob(chunks, { type: next.mimeType }));
        if (mounted.current) onAudio(wav);
      } catch {
        if (mounted.current) setError(new Error("The browser could not read its own recording. Try again, or upload a file."));
      } finally {
        if (mounted.current) setConverting(false);
      }
    };
    setSeconds(0);
    next.start();
  };
  const consent = useConsent("microphone", () => void record());

  const on = mic.state === "on";
  useEffect(() => {
    if (!on) return;
    const started = performance.now();
    const timer = window.setInterval(() => {
      const elapsed = (performance.now() - started) / 1000;
      setSeconds(elapsed);
      if (elapsed >= maxSeconds - 0.5) finish();
    }, 100);
    return () => window.clearInterval(timer);
  }, [on, maxSeconds, finish]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        {on ? <Button variant="danger" onClick={finish}><Square aria-hidden />Stop recording</Button>
          : <Button variant="primary" disabled={disabled || converting || mic.state === "starting"} onClick={consent.ask}><Mic aria-hidden />{mic.state === "starting" ? "Waiting for permission" : converting ? "Preparing clip" : "Record"}</Button>}
        {!on && <FilePicker label="Upload audio" accept=".wav,.mp3,.flac,.ogg" maxBytes={limits?.audio_bytes ?? 10 * 1024 * 1024} onError={setError} onFile={(file) => { setError(null); onAudio(file); }} />}
        {on && <OnAir>Microphone on</OnAir>}
        {on && <span className="font-mono tabular-nums">{seconds.toFixed(1)} s</span>}
      </div>
      {on && mic.stream && <Level stream={mic.stream} />}
      <p className="text-xs text-muted">Speak for at least 3 seconds. WAV, MP3, FLAC or OGG, up to {maxSeconds} seconds and 10 MB.</p>
      <DeviceProblem state={mic.state} device="microphone" onRetry={() => void record()} />
      {error && <ErrorState error={error} />}
      {consent.dialog}
    </div>
  );
}
