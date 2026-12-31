import { ArrowRight } from "lucide-react";
import { Link } from "react-router";
import { ProbabilityBars } from "@/components/Results";
import { Button } from "@/components/ui/button";
import { Badge, Card, CardTitle, Empty, ErrorState, Loading, PageHeader } from "@/components/ui/parts";
import { useHealth } from "@/hooks/queries";
import { percent, title } from "@/lib/emotions";
import { history } from "@/lib/history";
import { NAV } from "@/nav";

const START = [
  { to: "/face", text: "Webcam or photo. One face at a time." },
  { to: "/voice", text: "Record or upload up to 60 seconds." },
  { to: "/stress", text: "Three scores, with each one's effect shown." },
  { to: "/combined", text: "Face and voice weighed together." },
];

export function Overview() {
  const health = useHealth();
  const last = history.use()[0];
  return (
    <>
      <PageHeader title="Overview">MIRA reads emotion signals from a face and a voice with small models that run on a normal CPU, and shows how sure each one is. It is a demo of pattern recognition, not a diagnostic tool.</PageHeader>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {START.map(({ to, text }) => {
          const item = NAV.find((n) => n.to === to);
          if (!item) return null;
          const Icon = item.icon;
          return (
            <Link key={to} to={to} className="group flex flex-col rounded-lg border bg-surface p-4 transition-colors duration-150 hover:border-accent">
              <Icon aria-hidden className="size-5 text-accent" />
              <span className="mt-4 flex items-center justify-between text-base font-semibold">{item.label}<ArrowRight aria-hidden className="size-4 text-muted transition-transform duration-150 group-hover:translate-x-1" /></span>
              <span className="mt-1 text-muted">{text}</span>
            </Link>
          );
        })}
      </div>
      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card>
          <CardTitle>Models</CardTitle>
          {health.isPending ? <Loading label="Checking the models" /> : health.error ? <ErrorState error={health.error} onRetry={() => void health.refetch()} /> : (
            <ul className="divide-y">
              {health.data.models.map((m) => (
                <li key={m.id} className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 py-3 first:pt-0 last:pb-0">
                  <span><span className="font-medium">{title(m.name)}</span> <span className="ml-1 font-mono text-xs text-muted">{m.version}</span></span>
                  <Badge tone={m.status === "ready" ? "accent" : "danger"}>{title(m.status)}</Badge>
                  {m.message && <p className="w-full text-muted">{m.message}</p>}
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card>
          <CardTitle aside={last && <Button asChild size="sm" variant="ghost"><Link to="/history">History</Link></Button>}>Last result</CardTitle>
          {last ? (
            <>
              <p className="flex flex-wrap items-baseline gap-x-3"><span className="text-xl font-semibold">{title(last.label)}</span><span className="font-mono text-muted">{percent(last.confidence)}</span></p>
              <p className="mt-1 mb-4 text-muted">{title(last.kind)}, {new Date(last.at).toLocaleString()}</p>
              <ProbabilityBars probabilities={last.probabilities} color={last.kind === "stress" ? () => "var(--accent)" : undefined} />
            </>
          ) : <Empty title="No results yet">Run a check and the latest result shows here. Results stay in this browser.</Empty>}
        </Card>
      </div>
    </>
  );
}
