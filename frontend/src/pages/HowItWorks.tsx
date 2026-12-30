import { useState } from "react";
import { Card, CardTitle, ErrorState, Loading, Notice, PageHeader, ScrollX } from "@/components/ui/parts";
import { useModels } from "@/hooks/queries";
import { cn } from "@/lib/cn";
import { title } from "@/lib/emotions";

const NODES = {
  photo: ["Photo or frame", "The file's real content is checked (JPEG, PNG or WebP), its pixel count is limited, and the rotation written by phones is applied. It is held in memory only."],
  detect: ["Find the face", "YuNet, a small detector from OpenCV, finds every face. The largest is cut out as a square with a 10% margin. With no face, MIRA stops here and shows no emotion."],
  face: ["Face model", "MobileNetV2 reads a 96 by 96 grey picture and gives seven probabilities. It is given raw 0 to 255 pixels because it scales them itself. Its built-in random flips and rotations are skipped so the same photo always gives the same answer."],
  sound: ["Recording", "Recordings become 16 kHz mono WAV in the browser. Uploads are read by libsndfile from memory. Silent clips and clips under one second are refused."],
  windows: ["3 second windows", "The model was trained on 3 seconds of speech, so longer clips are cut into windows of that length. A tail under 1.5 seconds is dropped."],
  voice: ["Voice model", "Each window becomes 40 numbers: the mean and spread of 20 MFCCs, which describe the colour of a sound. A support vector machine gives eight probabilities, and the windows are averaged."],
  fusion: ["Fusion", "Calm joins neutral so both signals share seven labels. Each signal is weighted by how sure it is and, once measured, by how reliable its model is."],
  scores: ["Three scores", "Depression, anxiety and stress scores on the training data's own scales. The other 18 inputs are optional and default to the training average."],
  stress: ["Stress model", "Logistic regression gives a stress level. Each input's effect is its coefficient times its standardised value, which is exact. It never touches the emotion result, because a stress level is not an emotion."],
} as const;
type Id = keyof typeof NODES;
const ROWS: { ids: Id[]; name: string }[] = [
  { name: "Face", ids: ["photo", "detect", "face"] },
  { name: "Voice", ids: ["sound", "windows", "voice"] },
];

export function HowItWorks() {
  const [picked, setPicked] = useState<Id>("detect");
  const models = useModels();
  const node = (id: Id, className?: string) => (
    <button key={id} type="button" aria-pressed={picked === id} onClick={() => setPicked(id)} className={cn("relative min-h-14 rounded-sm border border-control bg-raised px-3 py-2 text-center font-medium transition-colors duration-150 hover:border-accent", picked === id && "border-accent text-accent", className)}>{NODES[id][0]}</button>
  );
  return (
    <>
      <PageHeader title="How it works">Select a step to see what it does.</PageHeader>
      <Card>
        <div className="grid gap-4 md:grid-cols-[minmax(0,3fr)_minmax(0,1fr)]">
          <div className="space-y-4">
            {ROWS.map((row) => (
              <div key={row.name} role="group" aria-label={`${row.name} path`} className="grid grid-cols-3 gap-3 md:gap-6">
                {row.ids.map((id, i) => <div key={id} className="relative grid">{node(id)}<span aria-hidden className={cn("absolute top-1/2 left-full h-px w-3 bg-control md:w-6", i === 2 && "hidden md:block md:w-4")} /></div>)}
              </div>
            ))}
          </div>
          <div className="grid" role="group" aria-label="Fusion">{node("fusion")}</div>
        </div>
        <div role="group" aria-label="Stress path, separate" className="mt-6 grid grid-cols-2 gap-3 border-t border-dashed pt-6 md:gap-6">
          <div className="relative grid">{node("scores")}<span aria-hidden className="absolute top-1/2 left-full h-px w-3 bg-control md:w-6" /></div>{node("stress")}
        </div>
        <div aria-live="polite" className="mt-6 min-h-24 rounded-sm bg-raised p-4"><p className="font-medium">{NODES[picked][0]}</p><p className="mt-1 max-w-[72ch] text-muted">{NODES[picked][1]}</p></div>
      </Card>
      <Card className="mt-4">
        <CardTitle>Fusion formula</CardTitle>
        <ScrollX label="Fusion formula" className="rounded-sm bg-raised p-4 font-mono leading-7 whitespace-pre">{`P(y) = w_face × P_face(y) + w_voice × P_voice(y)
w_m  = r_m × c_m / Σ (r × c)
c_m  = max(0.05, 1 − entropy(P_m) / log 7)`}</ScrollX>
        <dl className="mt-4 grid gap-4 text-muted md:grid-cols-3">
          <div><dt className="font-medium text-text">c, certainty</dt><dd>1 when all probability is on one emotion, 0.05 when it is spread evenly.</dd></div>
          <div><dt className="font-medium text-text">r, reliability</dt><dd>The model's macro F1 on held-out data. Until both models have one, r is 1 for each.</dd></div>
          <div><dt className="font-medium text-text">Disagreement</dt><dd>Jensen-Shannon divergence between the two signals. Above the threshold, a warning appears over the label.</dd></div>
        </dl>
      </Card>
      <Card className="mt-4">
        <CardTitle>Model details</CardTitle>
        {models.isPending ? <Loading label="Loading model details" /> : models.error ? <ErrorState error={models.error} onRetry={() => void models.refetch()} /> : (
          <div className="grid gap-6 md:grid-cols-2">
            {models.data.models.map((m) => (
              <div key={m.id}><h3 className="font-medium">{title(m.name)} <span className="font-mono text-xs text-muted">{m.version}</span></h3>
                <dl className="mt-2 space-y-1 text-muted">{[["Design", m.architecture], ["Input", m.input], ["Training data", m.training_data]].map(([k, v]) => <div key={k}><dt className="inline text-text">{k}: </dt><dd className="inline">{v}</dd></div>)}</dl>
              </div>
            ))}
          </div>
        )}
        <div className="mt-6"><Notice>“Uncertain” appears when the strongest probability is below the threshold. The thresholds are starting points and have not been tuned.</Notice></div>
      </Card>
    </>
  );
}
