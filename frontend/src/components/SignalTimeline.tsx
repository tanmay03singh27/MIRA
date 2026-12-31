import { useId, useState, type KeyboardEvent } from "react";
import { EMOTIONS, emotionColor, percent, title, type Probabilities } from "@/lib/emotions";
import { cn } from "@/lib/cn";

/** One reading. `probabilities` is null where there was nothing to read: no face, or silence. */
export type Sample = { start: number; end: number; probabilities: Probabilities | null };

type Props = {
  samples: Sample[];
  from: number;
  to: number;
  label: string;
  /** Shown on the right when the pointer is not over the strip. */
  current?: Probabilities | null;
  formatTime?: (t: number) => string;
  gapLabel?: string;
};

const LANE = 24;

/**
 * MIRA's signature view: seven lanes, one per emotion, like channels on a logic analyser.
 * Height and the number carry the value; position and the name carry the identity, so colour is never needed alone.
 */
export function SignalTimeline({ samples, from, to, label, current = null, formatTime = (t) => `${t.toFixed(1)} s`, gapLabel = "no reading" }: Props) {
  const [picked, setPicked] = useState<number | null>(null);
  const hint = useId();
  const span = Math.max(to - from, 1e-6);
  const visible = samples.filter((s) => s.end > from && s.start < to);
  const active = picked === null ? undefined : visible[Math.min(picked, visible.length - 1)];
  const shown = active ? active.probabilities : current;
  const x = (t: number) => ((Math.min(Math.max(t, from), to) - from) / span) * 100;

  const onKeyDown = (event: KeyboardEvent) => {
    if (!visible.length || (event.key !== "ArrowLeft" && event.key !== "ArrowRight" && event.key !== "Escape")) return;
    event.preventDefault();
    if (event.key === "Escape") return setPicked(null);
    const step = event.key === "ArrowLeft" ? -1 : 1;
    setPicked((p) => Math.min(visible.length - 1, Math.max(0, (p ?? visible.length) + step)));
  };

  return (
    <figure className="min-w-0">
      <div className="grid grid-cols-[72px_minmax(0,1fr)_44px] gap-x-2">
        <div aria-hidden>
          {EMOTIONS.map((e) => (
            <div key={e} style={{ height: LANE }} className="flex items-center gap-2 text-xs text-muted">
              <span className="size-2 shrink-0 rounded-full" style={{ background: emotionColor(e) }} />{title(e)}
            </div>
          ))}
        </div>
        <div
          role="group" tabIndex={0} aria-label={label} aria-describedby={hint}
          className="relative overflow-hidden rounded-sm bg-raised" style={{ height: LANE * 7 }}
          onKeyDown={onKeyDown} onBlur={() => setPicked(null)} onPointerLeave={() => setPicked(null)}
          onPointerMove={(event) => {
            const box = event.currentTarget.getBoundingClientRect();
            const t = from + ((event.clientX - box.left) / box.width) * span;
            const at = visible.findIndex((s) => t >= s.start && t < s.end);
            setPicked(at === -1 ? null : at);
          }}
        >
          <svg aria-hidden shapeRendering="crispEdges" width="100%" height="100%" viewBox={`0 0 100 ${LANE * 7}`} preserveAspectRatio="none" className="absolute inset-0">
            {visible.map((s) => {
              const left = x(s.start);
              const width = Math.max(x(s.end) - left, 0.15);
              if (!s.probabilities) return <rect key={s.start} x={left} width={width} y={0} height={LANE * 7} fill="var(--border)" opacity={0.6} />;
              const p = s.probabilities;
              return EMOTIONS.map((e, i) => {
                const height = Math.max(2, Math.round(p[e] * (LANE - 4)));
                return <rect key={`${s.start}-${e}`} x={left} width={width} y={(i + 1) * LANE - 1 - height} height={height} fill={emotionColor(e)} opacity={active && active !== s ? 0.45 : 1} />;
              });
            })}
            {EMOTIONS.slice(1).map((e, i) => <line key={e} x1={0} x2={100} y1={(i + 1) * LANE} y2={(i + 1) * LANE} stroke="var(--border)" vectorEffect="non-scaling-stroke" />)}
          </svg>
          {active && <span aria-hidden className="absolute inset-y-0 w-px bg-text" style={{ left: `${x((active.start + active.end) / 2)}%` }} />}
          {!visible.length && <span className="absolute inset-0 grid place-items-center text-muted">Waiting for a signal</span>}
        </div>
        <div aria-hidden className="text-right font-mono text-xs tabular-nums">
          {EMOTIONS.map((e) => (
            <div key={e} style={{ height: LANE }} className={cn("flex items-center justify-end", !shown && "text-muted")}>{shown ? percent(shown[e]) : "–"}</div>
          ))}
        </div>
      </div>
      <figcaption className="mt-2 flex justify-between gap-2 pr-[52px] pl-20 font-mono text-xs text-muted">
        <span>{formatTime(from)}</span>
        <span aria-live={picked === null ? "off" : "polite"}>
          {active && `${formatTime(active.start)}${active.probabilities ? "" : `: ${gapLabel}`}`}
          {active?.probabilities && <span className="sr-only">{EMOTIONS.map((e) => ` ${e} ${percent(active.probabilities?.[e] ?? 0)}`).join(",")}</span>}
        </span>
        <span>{formatTime(to)}</span>
      </figcaption>
      <p id={hint} className="sr-only">Use the left and right arrow keys to read each point.</p>
    </figure>
  );
}
