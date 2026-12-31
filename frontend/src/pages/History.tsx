import { Download, Trash2 } from "lucide-react";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { SignalTimeline } from "@/components/SignalTimeline";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { Card, CardTitle, Empty, PageHeader, ScrollX } from "@/components/ui/parts";
import { percent, title } from "@/lib/emotions";
import { history, toCsv, type Entry, type Kind } from "@/lib/history";

const PAGE = 25;
const select = "h-10 rounded-sm border border-control bg-bg px-3";

function perDay(entries: Entry[]) {
  const days = new Map<string, number>();
  for (const e of [...entries].reverse()) {
    const day = new Date(e.at).toLocaleDateString(undefined, { day: "numeric", month: "short" });
    days.set(day, (days.get(day) ?? 0) + 1);
  }
  return [...days].slice(-14).map(([day, results]) => ({ day, results }));
}

function download(entries: Entry[]) {
  const url = URL.createObjectURL(new Blob([toCsv(entries)], { type: "text/csv" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "mira-history.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function HistoryPage() {
  const all = history.use();
  const [kind, setKind] = useState<Kind | "all">("all");
  const [label, setLabel] = useState("all");
  const [shown, setShown] = useState(PAGE);
  const [confirm, setConfirm] = useState(false);
  const ofKind = all.filter((e) => kind === "all" || e.kind === kind);
  const entries = ofKind.filter((e) => label === "all" || e.label === label);
  const trend = entries.filter((e) => e.emotions).slice(0, 60).reverse();

  return (
    <>
      <PageHeader title="History">Results are kept in this browser only, never on the server. Photos and recordings are never kept. Anyone who uses this browser can see this list.</PageHeader>
      {!all.length ? <Empty title="No results yet">Results from the Face, Voice, Stress check and Combined screens are listed here.</Empty> : (
        <div className="space-y-4">
          <div className="flex flex-wrap items-end gap-3">
            <label className="flex flex-col gap-1 text-xs text-muted">Type
              <select value={kind} onChange={(e) => { setKind(e.target.value as Kind | "all"); setLabel("all"); setShown(PAGE); }} className={`${select} text-sm text-text`}>
                {["all", "face", "voice", "stress", "combined"].map((k) => <option key={k} value={k}>{title(k)}</option>)}
              </select>
            </label>
            <label className="flex flex-col gap-1 text-xs text-muted">Label
              <select value={label} onChange={(e) => { setLabel(e.target.value); setShown(PAGE); }} className={`${select} text-sm text-text`}>
                {["all", ...new Set(ofKind.map((e) => e.label))].map((l) => <option key={l} value={l}>{title(l)}</option>)}
              </select>
            </label>
            <div className="ml-auto flex gap-2">
              <Button disabled={!entries.length} onClick={() => download(entries)}><Download aria-hidden />Export CSV</Button>
              <Button variant="danger" onClick={() => setConfirm(true)}><Trash2 aria-hidden />Delete all</Button>
            </div>
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardTitle>Emotion trend</CardTitle>
              {trend.length ? <SignalTimeline label="Emotion results, oldest to newest" samples={trend.map((e, i) => ({ start: i, end: i + 1, probabilities: e.emotions }))} from={0} to={trend.length} formatTime={(t) => (t >= trend.length ? "newest" : t === 0 ? "oldest" : `result ${t + 1}`)} current={trend.at(-1)?.emotions} />
                : <Empty title="No emotion results in this view" />}
            </Card>
            <Card>
              <CardTitle>Results per day</CardTitle>
              <ResponsiveContainer width="100%" height={196}>
                <BarChart data={perDay(entries)} margin={{ left: -28 }}>
                  <CartesianGrid stroke="var(--border)" vertical={false} />
                  <XAxis dataKey="day" stroke="var(--muted)" fontSize={12} tickLine={false} />
                  <YAxis allowDecimals={false} stroke="var(--muted)" fontSize={12} tickLine={false} axisLine={false} />
                  <Tooltip cursor={{ fill: "var(--raised)" }} contentStyle={{ background: "var(--raised)", border: "1px solid var(--border)", borderRadius: 8 }} />
                  <Bar dataKey="results" name="Results" fill="var(--accent)" radius={[4, 4, 0, 0]} maxBarSize={32} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </Card>
          </div>
          <Card>
            <ScrollX label="Results table"><table className="w-full min-w-[480px] text-left">
              <caption className="mb-3 text-left text-muted">{entries.length} result{entries.length === 1 ? "" : "s"}</caption>
              <thead className="text-xs text-muted"><tr>{["Time", "Type", "Label", "Confidence", "Note"].map((h) => <th key={h} scope="col" className="pb-2 font-medium">{h}</th>)}</tr></thead>
              <tbody>
                {entries.slice(0, shown).map((e) => (
                  <tr key={e.id} className="border-t"><td className="py-2 pr-3 whitespace-nowrap text-muted">{new Date(e.at).toLocaleString()}</td><td className="pr-3">{title(e.kind)}</td><td className="pr-3 font-medium">{title(e.label)}</td><td className="pr-3 font-mono tabular-nums">{percent(e.confidence)}</td><td className="text-muted">{e.note}</td></tr>
                ))}
              </tbody>
            </table></ScrollX>
            {entries.length > shown && <Button size="sm" className="mt-4" onClick={() => setShown(shown + PAGE)}>Show more</Button>}
          </Card>
        </div>
      )}
      <Dialog open={confirm} onClose={() => setConfirm(false)} title="Delete all results?" description={<p>This removes {all.length} saved result{all.length === 1 ? "" : "s"} from this browser. It cannot be undone.</p>}>
        <Button variant="ghost" onClick={() => setConfirm(false)}>Cancel</Button>
        <Button variant="danger" onClick={() => { history.set([]); setConfirm(false); }}>Delete all</Button>
      </Dialog>
    </>
  );
}
