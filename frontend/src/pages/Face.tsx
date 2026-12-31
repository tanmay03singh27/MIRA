import { useMutation } from "@tanstack/react-query";
import { Camera, ScanFace, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { FaceStage, useObjectUrl } from "@/components/FaceStage";
import { DeviceProblem, FilePicker, OnAir, useConsent } from "@/components/Media";
import { Meta, ProbabilityBars, Reading, Warnings } from "@/components/Results";
import { SignalTimeline } from "@/components/SignalTimeline";
import { Button } from "@/components/ui/button";
import { Badge, Card, CardTitle, Empty, ErrorState, Loading, Notice, PageHeader } from "@/components/ui/parts";
import { useModels } from "@/hooks/queries";
import { useLiveFace } from "@/hooks/useLiveFace";
import { useMedia } from "@/hooks/useMedia";
import { api, type FacePrediction } from "@/lib/api";
import { topEmotion } from "@/lib/emotions";
import { remember } from "@/lib/history";
import { settings } from "@/lib/settings";

const save = (r: FacePrediction, note: string) => remember({ kind: "face", label: r.label, confidence: r.confidence, probabilities: r.probabilities, emotions: r.probabilities, note });

export function Face() {
  const prefs = settings.use();
  const models = useModels().data;
  const video = useRef<HTMLVideoElement>(null);
  const [photo, setPhoto] = useState<Blob | null>(null);
  const [fromCamera, setFromCamera] = useState(false);
  const [fileError, setFileError] = useState<Error | null>(null);
  const url = useObjectUrl(photo);
  const constraints = useCallback((): MediaStreamConstraints => {
    const id = settings.get().cameraId;
    return { video: { ...(id ? { deviceId: { exact: id } } : { facingMode: "user" }), width: { ideal: 1280 }, height: { ideal: 720 } } };
  }, []);
  const camera = useMedia(constraints);
  const on = camera.state === "on";
  const { live, lastFrame, reset } = useLiveFace(video, on, prefs.liveRate, prefs.thresholds);
  const upload = useMutation({ mutationFn: (file: Blob) => api.face(file, prefs.thresholds), onSuccess: (r) => save(r, "photo") });
  const explain = useMutation({ mutationFn: (input: { image: Blob; label: string }) => api.explainFace(input.image, input.label) });

  useEffect(() => {
    if (video.current) video.current.srcObject = camera.stream;
  }, [camera.stream]);

  const clear = () => {
    setPhoto(null);
    setFileError(null);
    upload.reset();
    explain.reset();
    reset();
  };
  const start = () => {
    clear();
    setFromCamera(true); // shown mirrored, live and after stopping, as people expect of a selfie view
    void camera.start();
  };
  const consent = useConsent("camera", start);
  const stop = () => {
    camera.stop();
    if (live.result && lastFrame.current) {
      setPhoto(lastFrame.current); // the exact frame behind the last answer, so it can be explained
      save(live.result, "last live frame");
    }
  };

  const threshold = prefs.thresholds.uncertain ?? models?.thresholds.uncertain ?? 0;
  const result = photo && upload.data ? upload.data : live.result;
  // Live readings are smoothed over time; a photo or the stopped frame shows the model's exact output.
  const probabilities = on ? live.smoothed : (result?.probabilities ?? null);
  const top = probabilities && topEmotion(probabilities);
  const confidence = probabilities && top ? probabilities[top] : 0;
  const idle = !on && !photo;
  const error = fileError ?? upload.error;

  return (
    <>
      <PageHeader title="Face">Reads the expression on one face. A frown or a smile does not prove what someone feels.</PageHeader>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Card>
          <div className="mb-4 flex flex-wrap items-center gap-2">
            {on ? <Button variant="danger" onClick={stop}><Square aria-hidden />Stop camera</Button>
              : <Button variant="primary" disabled={camera.state === "starting"} onClick={consent.ask}><Camera aria-hidden />{camera.state === "starting" ? "Waiting for permission" : "Start camera"}</Button>}
            {!on && <FilePicker label="Upload photo" accept="image/jpeg,image/png,image/webp" maxBytes={models?.limits.image_bytes ?? 5 * 1024 * 1024} onError={(e) => { clear(); setFileError(e); }} onFile={(file) => { clear(); setFromCamera(false); setPhoto(file); upload.mutate(file); }} />}
            {on && <OnAir>Camera on</OnAir>}
          </div>
          {idle ? (
            ["off", "starting"].includes(camera.state) ? <Empty icon={ScanFace} title="No picture yet">Start the camera, or upload a JPEG, PNG or WebP photo up to 5 MB with one clear face.</Empty>
              : <DeviceProblem state={camera.state} device="camera" onRetry={start} />
          ) : (
            <FaceStage videoRef={video} photo={on ? null : url} mirrored={on || fromCamera} result={on && live.noFace ? null : result ?? null} explanation={on ? null : explain.data} />
          )}
          {!on && photo && result && (
            <div className="mt-4 space-y-3">
              <Button size="sm" disabled={explain.isPending} onClick={() => explain.mutate({ image: photo, label: result.top_label })}>{explain.isPending ? "Working" : "Show what influenced this"}</Button>
              {explain.data && <Notice title={`Highlighted areas raised the score for “${explain.data.label}”`}>{explain.data.note} The map is coarse: the model's last layer sees the face as a 3 by 3 grid.</Notice>}
              {explain.error && <ErrorState error={explain.error} />}
            </div>
          )}
        </Card>
        <Card aria-live="off">
          <CardTitle aside={on && <Badge>Smoothed</Badge>}>Reading</CardTitle>
          {error ? <ErrorState error={error} /> : on && live.error ? <ErrorState error={live.error} /> : upload.isPending ? <Loading label="Analysing the photo" className="h-64" />
            : on && live.noFace ? <Empty title="No face in view">Face the camera in good light. No emotion is shown without a face.</Empty>
              : probabilities && top && result ? (
                <div className="space-y-6">
                  <Reading label={confidence >= threshold ? top : "uncertain"} topLabel={top} confidence={confidence} />
                  <ProbabilityBars probabilities={probabilities} />
                  <Warnings items={result.warnings} />
                  <Meta version={result.model_version} latency={result.latency_ms} />
                </div>
              ) : on ? <Loading label="Waiting for the first reading" className="h-64" /> : <p className="text-muted">Results appear here.</p>}
        </Card>
        {(on || live.samples.length > 0) && (
          <Card className="lg:col-span-2">
            <CardTitle aside={<span className="text-xs text-muted">Last 60 seconds, before smoothing</span>}>Signal timeline</CardTitle>
            <SignalTimeline label="Face emotion over time" samples={live.samples} from={Math.max(0, live.seconds - 60)} to={Math.max(live.seconds, 10)} current={on && live.noFace ? null : live.smoothed} gapLabel="no face" />
          </Card>
        )}
      </div>
      {consent.dialog}
    </>
  );
}
