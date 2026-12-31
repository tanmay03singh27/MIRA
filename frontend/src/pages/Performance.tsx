import { ChartNoAxesColumn } from "lucide-react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Card, CardTitle, Empty, ErrorState, Loading, Notice, PageHeader, ScrollX } from "@/components/ui/parts";
import { useModels } from "@/hooks/queries";
import type { Metrics } from "@/lib/api";
import { percent, title } from "@/lib/emotions";

const NAMES: Record<string, string> = { accuracy: "Accuracy", balanced_accuracy: "Balanced accuracy", macro_f1: "Macro F1", weighted_f1: "Weighted F1", roc_auc: "ROC AUC", ece: "Calibration error" };

function Confusion({ data }: { data: NonNullable<Metrics["confusion_matrix"]> }) {
  return (
    <ScrollX label="Confusion matrix">
      <table className="text-center font-mono text-xs">
        <caption className="mb-2 text-left font-sans text-muted">Rows are the true label, columns the prediction. Darker means a larger share of the row.</caption>
        <thead><tr><td />{data.labels.map((l) => <th key={l} scope="col" className="p-1 font-normal text-muted">{l.slice(0, 5)}</th>)}</tr></thead>
        <tbody>
          {data.matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0) || 1;
            return (
              <tr key={data.labels[i]}>
                <th scope="row" className="p-1 text-right font-normal text-muted">{data.labels[i]}</th>
                {row.map((n, j) => <td key={data.labels[j]} className="size-11 border-2 border-surface" title={percent(n / total, 1)} style={{ background: `color-mix(in srgb, var(--accent) ${Math.round((n / total) * 55)}%, var(--raised))` }}>{n}</td>)}
              </tr>
            );
          })}
        </tbody>
      </table>
    </ScrollX>
  );
}

function Curves({ data }: { data: Record<string, number>[] }) {
  const series = [["loss", "Training loss", "var(--e-sad)"], ["val_loss", "Validation loss", "var(--e-surprise)"]].filter(([key]) => key && data.some((d) => key in d));
  return (
    <ResponsiveContainer width="100%" height={240}>
      <LineChart data={data} margin={{ left: -16, right: 8 }}>
        <CartesianGrid stroke="var(--border)" vertical={false} />
        <XAxis dataKey="epoch" stroke="var(--muted)" fontSize={12} tickLine={false} />
        <YAxis stroke="var(--muted)" fontSize={12} tickLine={false} axisLine={false} />
        <Tooltip contentStyle={{ background: "var(--raised)", border: "1px solid var(--border)", borderRadius: 8 }} />
        <Legend formatter={(value: string) => <span style={{ color: "var(--text)" }}>{value}</span>} />
        {series.map(([key, name, color]) => <Line key={key} dataKey={key} name={name} stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} />)}
      </LineChart>
    </ResponsiveContainer>
  );
}

function MetricsCard({ item }: { item: Metrics }) {
  const honest = item.status === "held_out";
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-2"><Badge tone={honest ? "accent" : "warn"}>{honest ? "Held-out test" : "Reported earlier, not reproduced"}</Badge><span className="font-mono text-xs text-muted">{item.version}</span></div>
      <dl className="grid grid-cols-2 gap-4 sm:grid-cols-3">
        {Object.entries(item.metrics).map(([key, value]) => <div key={key}><dt className="text-xs text-muted">{NAMES[key] ?? title(key)}</dt><dd className="font-mono text-xl tabular-nums">{key === "accuracy" || key === "balanced_accuracy" ? percent(value, 2) : value.toFixed(3)}</dd></div>)}
      </dl>
      <dl className="space-y-1 text-muted">
        {[["Data", item.dataset], ["Split", item.split], ["Source", item.source]].map(([k, v]) => <div key={k}><dt className="inline font-medium text-text">{k}: </dt><dd className="inline">{v}</dd></div>)}
      </dl>
      {item.notes.map((note) => <Notice key={note}>{note}</Notice>)}
      {item.confusion_matrix && <Confusion data={item.confusion_matrix} />}
      {item.per_class && (
        <ScrollX label="Scores per class">
          <table className="w-full text-right font-mono text-xs tabular-nums">
            <thead className="text-muted"><tr><th scope="col" className="py-1 text-left font-normal">Class</th>{["Precision", "Recall", "F1", "Clips"].map((h) => <th key={h} scope="col" className="font-normal">{h}</th>)}</tr></thead>
            <tbody>{Object.entries(item.per_class).map(([label, c]) => <tr key={label} className="border-t"><th scope="row" className="py-1 text-left font-normal">{label}</th><td>{c.precision.toFixed(2)}</td><td>{c.recall.toFixed(2)}</td><td>{c.f1.toFixed(2)}</td><td>{c.support}</td></tr>)}</tbody>
          </table>
        </ScrollX>
      )}
      {item.curves && item.curves.length > 0 && <Curves data={item.curves} />}
    </div>
  );
}

export function Performance() {
  const models = useModels();
  const known = ["face", "voice", "stress", "fusion"];
  return (
    <>
      <PageHeader title="Model performance">Every number here is read from a metrics file in the repository. Where nothing was measured, nothing is shown.</PageHeader>
      {models.isPending ? <Loading label="Loading metrics" className="h-96" /> : models.error ? <ErrorState error={models.error} onRetry={() => void models.refetch()} /> : (
        <div className="grid items-start gap-4 lg:grid-cols-2">
          {known.map((id) => {
            const items = models.data.metrics.filter((m) => m.model === id);
            return (
              <Card key={id}>
                <CardTitle>{title(id)}</CardTitle>
                {items.length ? <div className="space-y-8">{items.map((m) => <MetricsCard key={m.version + m.status} item={m} />)}</div>
                  : <Empty icon={ChartNoAxesColumn} title="Not measured yet">Run the {id} notebook in training/, then copy its metrics file to artifacts/metrics/.</Empty>}
              </Card>
            );
          })}
        </div>
      )}
    </>
  );
}
