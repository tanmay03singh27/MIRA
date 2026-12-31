import { AlertTriangle, CircleSlash, Info, type LucideIcon } from "lucide-react";
import type { ComponentProps, ReactNode } from "react";
import { ApiError } from "@/lib/api";
import { cn } from "@/lib/cn";
import { Button } from "./button";

export function Card({ className, ...props }: ComponentProps<"section">) {
  return <section className={cn("min-w-0 rounded-lg border bg-surface p-4 md:p-6", className)} {...props} />;
}

export function CardTitle({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
      <h2 className="text-base font-semibold">{children}</h2>
      {aside}
    </div>
  );
}

/** Wide content scrolls inside this box; it takes focus so the keyboard can scroll it too. */
export function ScrollX({ label, className, children }: { label: string; className?: string; children: ReactNode }) {
  return <div role="region" aria-label={label} tabIndex={0} className={cn("overflow-x-auto", className)}>{children}</div>;
}

export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="mb-6">
      <h1 tabIndex={-1} className="text-xl font-semibold tracking-tight">{title}</h1>
      {children && <p className="mt-1 max-w-[68ch] text-muted">{children}</p>}
    </header>
  );
}

export function Badge({ tone = "muted", children }: { tone?: "muted" | "accent" | "warn" | "danger"; children: ReactNode }) {
  const tones = { muted: "text-muted border-border", accent: "text-accent border-accent/40", warn: "text-warn border-warn/40", danger: "text-danger border-danger/40" };
  return <span className={cn("inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-medium", tones[tone])}>{children}</span>;
}

export const Skeleton = ({ className }: { className?: string }) => (
  <div aria-hidden className={cn("animate-pulse rounded-sm bg-raised", className)} />
);

export function Loading({ label = "Loading", className = "h-40" }: { label?: string; className?: string }) {
  return (
    <div role="status">
      <span className="sr-only">{label}</span>
      <Skeleton className={className} />
    </div>
  );
}

function Message({ icon: Icon, title, children, action, className, role }: { icon: LucideIcon; title: string; children?: ReactNode; action?: ReactNode; className?: string; role?: string }) {
  return (
    <div role={role} className={cn("flex flex-col items-center gap-2 rounded-lg border border-dashed px-4 py-8 text-center", className)}>
      <Icon aria-hidden className="size-5 text-muted" />
      <p className="font-medium">{title}</p>
      {children && <div className="max-w-[52ch] text-muted">{children}</div>}
      {action && <div className="mt-2 flex flex-wrap justify-center gap-2">{action}</div>}
    </div>
  );
}

export const Empty = (props: { title: string; children?: ReactNode; action?: ReactNode; icon?: LucideIcon }) => <Message {...props} icon={props.icon ?? CircleSlash} />;

const TITLES: Record<string, string> = {
  offline: "Server not reachable", no_face: "No face found", silent_audio: "No sound in this clip", audio_too_short: "Clip too short", audio_too_long: "Clip too long",
  too_large: "File too large", invalid_image: "Image not readable", invalid_audio: "Audio not readable", model_unavailable: "Model unavailable", rate_limited: "Too many requests",
};

export function ErrorState({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const known = error instanceof ApiError;
  return (
    <Message role="alert" icon={AlertTriangle} className="border-danger/40" title={(known && TITLES[error.code]) || "This did not work"} action={onRetry && <Button size="sm" onClick={onRetry}>Try again</Button>}>
      {error instanceof Error ? error.message : "An unknown error occurred."}
    </Message>
  );
}

export function Notice({ tone = "muted", children, title }: { tone?: "muted" | "warn"; title?: string; children: ReactNode }) {
  const Icon = tone === "warn" ? AlertTriangle : Info;
  return (
    <div className={cn("flex gap-3 rounded-sm border bg-raised p-3", tone === "warn" && "border-warn/40")}>
      <Icon aria-hidden className={cn("mt-0.5 size-4 shrink-0", tone === "warn" ? "text-warn" : "text-muted")} />
      <div className="min-w-0 text-muted">{title && <p className="font-medium text-text">{title}</p>}{children}</div>
    </div>
  );
}
