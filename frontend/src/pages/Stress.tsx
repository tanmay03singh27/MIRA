import { useMutation } from "@tanstack/react-query";
import { StressResult } from "@/components/Results";
import { StressForm } from "@/components/StressForm";
import { Card, CardTitle, ErrorState, Loading, Notice, PageHeader } from "@/components/ui/parts";
import { useModels } from "@/hooks/queries";
import { api } from "@/lib/api";
import { rememberStress } from "@/lib/history";

export const StressCaveat = () => (
  <Notice tone="warn" title="Demonstration only">
    The model's training data looks computer-generated, and its answer is almost entirely a weighted sum of these three scores. The scales belong to that dataset. They are not the scales of any clinical questionnaire, so do not enter results from one.
  </Notice>
);

export function Stress() {
  const models = useModels();
  const predict = useMutation({ mutationFn: api.stress, onSuccess: rememberStress });
  return (
    <>
      <PageHeader title="Stress check">Turns three scores into a stress level and shows how each one counted. This is a level, not an emotion.</PageHeader>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="space-y-6">
          <StressCaveat />
          {models.isPending ? <Loading label="Loading the form" className="h-72" /> : models.error ? <ErrorState error={models.error} onRetry={() => void models.refetch()} />
            : <StressForm features={models.data.stress_features} submit="Check stress level" busy={predict.isPending} onSubmit={predict.mutate} />}
        </Card>
        <Card>
          <CardTitle>Result</CardTitle>
          {predict.isPending ? <Loading label="Calculating" className="h-64" /> : predict.error ? <ErrorState error={predict.error} />
            : predict.data ? <StressResult result={predict.data} features={models.data?.stress_features ?? []} /> : <p className="text-muted">Results appear here. Higher scores mean more of each.</p>}
        </Card>
      </div>
    </>
  );
}
