import { useMutation } from "@tanstack/react-query";
import { Camera, Check, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { FaceStage, useObjectUrl } from "@/components/FaceStage";
import { DeviceProblem, FilePicker, OnAir, useConsent } from "@/components/Media";
import { ProbabilityBars, Reading, StressResult } from "@/components/Results";
import { SignalTimeline } from "@/components/SignalTimeline";
import { StressForm } from "@/components/StressForm";
import { Button } from "@/components/ui/button";
import { Badge, Card, CardTitle, Empty, ErrorState, Loading, Notice, PageHeader } from "@/components/ui/parts";
import { Player, VoiceInput } from "@/components/VoiceInput";
import { useModels } from "@/hooks/queries";
import { useMedia } from "@/hooks/useMedia";
import { api, type CombinedPrediction, type StressFeature, type StressValues } from "@/lib/api";
import { cn } from "@/lib/cn";
import { percent, title } from "@/lib/emotions";
import { rememberCombined, rememberStress } from "@/lib/history";
import { settings } from "@/lib/settings";

const STEPS = ["Face", "Voice", "Stress check", "Result"] as const;

function Snapshot({ image, onImage }: { image: Blob | null; onImage: (image: Blob | null) => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const limits = useModels().data?.limits;
  const [error, setError] = useState<Error | null>(null);
  const url = useObjectUrl(image);
  const camera = useMedia(useCallback(() => {
    const id = settings.get().cameraId;
    return { video: id ? { deviceId: { exact: id } } : { facingMode: "user" } };
  }, []));
  const start = () => {
    setError(null);
    onImage(null);
    void camera.start();
  };
  const consent = useConsent("camera", start);
  const on = camera.state === "on";
  useEffect(() => {
    if (video.current) video.current.srcObject = camera.stream;
  }, [camera.stream]);

  const take = () => {
    const source = video.current;
    if (!source?.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = source.videoWidth;
    canvas.height = source.videoHeight;
    canvas.getContext("2d")?.drawImage(source, 0, 0);
    canvas.toBlob((blob) => {
      onImage(blob);
      camera.stop();
    }, "image/jpeg", 0.92);
  };
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        {on ? <><Button variant="primary" onClick={take}><Camera aria-hidden />Take photo</Button><Button onClick={camera.stop}>Cancel</Button><OnAir>Camera on</OnAir></>
          : <><Button variant={image ? "secondary" : "primary"} disabled={camera.state === "starting"} onClick={consent.ask}><Camera aria-hidden />{image ? "Retake" : "Start camera"}</Button>
            <FilePicker label="Upload photo" accept="image/jpeg,image/png,image/webp" maxBytes={limits?.image_bytes ?? 5 * 1024 * 1024} onError={setError} onFile={(file) => { setError(null); onImage(file); }} /></>}
      </div>
      {on || image ? <FaceStage videoRef={video} mirrored={on} photo={on ? null : url} result={null} /> : ["off", "starting"].includes(camera.state)
        ? <Empty title="No photo yet">Take or upload a photo with one clear face, or skip this step.</Empty> : <DeviceProblem state={camera.state} device="camera" onRetry={start} />}
      {error && <ErrorState error={error} />}
      {consent.dialog}
    </div>
  );
}

function FusedResult({ data, features }: { data: CombinedPrediction; features: StressFeature[] }) {
  const { emotion, voice } = data;
  const signals = Object.entries(emotion?.signals ?? {});
  return (
    <div className="space-y-4">
      {data.errors.map((e) => <Notice key={e.signal} tone="warn" title={`${title(e.signal)} was left out`}>{e.message}</Notice>)}
      {emotion ? (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card className="space-y-6">
            <div className="flex flex-wrap gap-2">
              {emotion.single_signal ? <Badge>Single signal</Badge> : <Badge tone={emotion.validated ? "accent" : "warn"}>{title(emotion.status)}</Badge>}
              {!emotion.single_signal && !emotion.signals_disagree && <Badge tone="accent">Signals agree</Badge>}
            </div>
            {emotion.signals_disagree && <Notice tone="warn" title="Signals disagree">Face and voice point to different emotions, so treat the combined label with care.</Notice>}
            <Reading label={emotion.label} topLabel={emotion.top_label} confidence={emotion.confidence} />
            <ProbabilityBars probabilities={emotion.probabilities} />
          </Card>
          <Card className="space-y-6">
            <div>
              <CardTitle>Weight of each signal</CardTitle>
              <ul className="space-y-4">
                {signals.map(([name, s]) => (
                  <li key={name}>
                    <div className="flex justify-between"><span className="font-medium">{title(name)}: {(name === "face" ? data.face : data.voice)?.top_label}</span><span className="font-mono tabular-nums">{percent(s.weight)}</span></div>
                    <div aria-hidden className="mt-1 h-2 rounded-full bg-raised"><div className="h-full rounded-full bg-accent" style={{ width: percent(s.weight) }} /></div>
                    <p className="mt-1 text-xs text-muted">certainty {s.certainty.toFixed(2)}, reliability {s.reliability.toFixed(2)}</p>
                  </li>
                ))}
              </ul>
            </div>
            {emotion.disagreement !== null && (
              <div>
                <div className="flex justify-between"><span className="font-medium">Disagreement</span><span className="font-mono tabular-nums">{emotion.disagreement.toFixed(2)}</span></div>
                <div aria-hidden className="mt-1 h-2 rounded-full bg-raised"><div className={cn("h-full rounded-full", emotion.signals_disagree ? "bg-warn" : "bg-accent")} style={{ width: percent(emotion.disagreement) }} /></div>
                <p className="mt-1 text-xs text-muted">Jensen-Shannon divergence. 0 means identical, 1 means no overlap.</p>
              </div>
            )}
            {!emotion.validated && !emotion.single_signal && <Notice>Both models count as equally reliable, because neither has an honest held-out score yet.</Notice>}
          </Card>
          {voice && <Card className="lg:col-span-2"><CardTitle>Voice over time</CardTitle><SignalTimeline label="Voice emotion over the clip" samples={voice.windows} from={0} to={voice.duration_seconds} current={voice.shared_probabilities} gapLabel="silent" /></Card>}
        </div>
      ) : <Notice>No emotion result: neither a face nor a voice was given.</Notice>}
      {data.stress && <Card><CardTitle aside={<Badge>Not part of the emotion result</Badge>}>Stress level</CardTitle><StressResult result={data.stress} features={features} /></Card>}
    </div>
  );
}

export function Combined() {
  const { thresholds } = settings.use();
  const models = useModels();
  const [step, setStep] = useState(0);
  const [image, setImage] = useState<Blob | null>(null);
  const [audio, setAudio] = useState<Blob | null>(null);
  const run = useMutation({
    mutationFn: (stress: StressValues | null) => api.combined(image, audio, stress, thresholds),
    onSuccess: (r) => {
      if (r.emotion) rememberCombined(r.emotion);
      if (r.stress) rememberStress(r.stress);
    },
  });
  const heading = useRef<HTMLHeadingElement>(null);
  const first = useRef(true);
  useEffect(() => {
    if (first.current) first.current = false;
    else heading.current?.focus();
  }, [step]);

  const finish = (stress: StressValues | null) => {
    setStep(3);
    run.mutate(stress);
  };
  const restart = () => {
    setImage(null);
    setAudio(null);
    run.reset();
    setStep(0);
  };
  const done = [image, audio, run.data?.stress, run.data];

  return (
    <>
      <PageHeader title="Combined">Weighs a face and a voice together. The surer signal counts for more, and the stress level stays separate.</PageHeader>
      <ol className="mb-4 grid grid-cols-4 gap-2" aria-label="Steps">
        {STEPS.map((name, i) => (
          <li key={name} aria-current={i === step ? "step" : undefined} className={cn("flex items-center gap-2 border-t-2 pt-2 text-xs md:text-sm", i === step ? "border-accent font-medium" : "border-border text-muted")}>
            {done[i] ? <Check aria-label="done" className="size-4 shrink-0 text-accent" /> : <span aria-hidden className="font-mono">{i + 1}</span>}{name}
          </li>
        ))}
      </ol>
      <h2 ref={heading} tabIndex={-1} className="sr-only">{`Step ${step + 1}: ${STEPS[step]}`}</h2>
      {step === 0 && <Card className="space-y-4"><Snapshot image={image} onImage={setImage} /></Card>}
      {step === 1 && <Card className="space-y-4"><VoiceInput onAudio={setAudio} />{audio && <Player audio={audio} />}</Card>}
      {step === 2 && (
        <Card className="space-y-6">
          {models.data ? <StressForm features={models.data.stress_features} submit="Add and see result" onSubmit={finish} /> : models.error ? <ErrorState error={models.error} /> : <Loading />}
          {!image && !audio && <Notice>Without a face or a voice there is no emotion result, only the stress level.</Notice>}
        </Card>
      )}
      {step === 3 && (run.isPending ? <Loading label="Combining the signals" className="h-72" /> : run.error ? <ErrorState error={run.error} /> : run.data && <FusedResult data={run.data} features={models.data?.stress_features ?? []} />)}
      <div className="mt-4 flex flex-wrap gap-2">
        {step > 0 && step < 3 && <Button onClick={() => setStep(step - 1)}>Back</Button>}
        {step === 0 && <Button variant={image ? "primary" : "secondary"} onClick={() => setStep(1)}>{image ? "Next: voice" : "Skip face"}</Button>}
        {step === 1 && <Button variant={audio ? "primary" : "secondary"} onClick={() => setStep(2)}>{audio ? "Next: stress check" : "Skip voice"}</Button>}
        {step === 2 && (image || audio) && <Button onClick={() => finish(null)}>Skip and see result</Button>}
        {step === 3 && !run.isPending && <Button onClick={restart}><RotateCcw aria-hidden />Start again</Button>}
      </div>
    </>
  );
}
