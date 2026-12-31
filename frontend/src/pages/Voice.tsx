import { useMutation } from "@tanstack/react-query";
import { AudioLines } from "lucide-react";
import { useState } from "react";
import { Meta, ProbabilityBars, Reading, Warnings } from "@/components/Results";
import { SignalTimeline } from "@/components/SignalTimeline";
import { Card, CardTitle, Empty, ErrorState, Loading, PageHeader } from "@/components/ui/parts";
import { Player, VoiceInput } from "@/components/VoiceInput";
import { api } from "@/lib/api";
import { remember } from "@/lib/history";
import { settings } from "@/lib/settings";

export function Voice() {
  const { thresholds } = settings.use();
  const [audio, setAudio] = useState<Blob | null>(null);
  const analyse = useMutation({
    mutationFn: (clip: Blob) => api.voice(clip, thresholds),
    onSuccess: (r) => remember({ kind: "voice", label: r.label, confidence: r.confidence, probabilities: r.probabilities, emotions: r.shared_probabilities, note: `${r.duration_seconds.toFixed(1)} s clip` }),
  });
  const result = analyse.data;
  return (
    <>
      <PageHeader title="Voice">Reads tone of voice, not words. The model learned from 24 North American actors, so everyday speech and other accents are harder for it.</PageHeader>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Card className="space-y-6">
          <VoiceInput disabled={analyse.isPending} onAudio={(clip) => { setAudio(clip); analyse.mutate(clip); }} />
          {audio ? <Player audio={audio} /> : <Empty icon={AudioLines} title="No clip yet">Record yourself, or upload a short clip of one person speaking.</Empty>}
        </Card>
        <Card>
          <CardTitle>Reading</CardTitle>
          {analyse.isPending ? <Loading label="Analysing the clip" className="h-64" /> : analyse.error ? <ErrorState error={analyse.error} /> : result ? (
            <div className="space-y-6">
              <Reading label={result.label} topLabel={result.top_label} confidence={result.confidence} />
              <ProbabilityBars probabilities={result.probabilities} />
              <Warnings items={result.warnings} />
              <Meta version={result.model_version} latency={result.latency_ms} />
            </div>
          ) : <p className="text-muted">Results appear here.</p>}
        </Card>
        {result && !analyse.isPending && (
          <Card className="lg:col-span-2">
            <CardTitle aside={<span className="text-xs text-muted">One reading per 3 seconds. Calm is counted as neutral.</span>}>Signal timeline</CardTitle>
            <SignalTimeline label="Voice emotion over the clip" samples={result.windows} from={0} to={Math.max(result.duration_seconds, 0.1)} current={result.shared_probabilities} gapLabel="silent" />
          </Card>
        )}
      </div>
    </>
  );
}
