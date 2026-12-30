import { useCallback, useEffect, useState, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { Card, CardTitle, PageHeader } from "@/components/ui/parts";
import { useModels } from "@/hooks/queries";
import { history } from "@/lib/history";
import { DEFAULTS, settings, updateSettings } from "@/lib/settings";

const select = "h-10 w-full rounded-sm border border-control bg-bg px-3 text-text sm:w-64";

function Row({ id, label, hint, children }: { id: string; label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 border-t py-4 first-of-type:border-t-0">
      <div className="max-w-[48ch]"><label htmlFor={id} className="font-medium">{label}</label>{hint && <p id={`${id}-hint`} className="text-muted">{hint}</p>}</div>
      {children}
    </div>
  );
}

function useDevices() {
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const load = useCallback(() => void navigator.mediaDevices?.enumerateDevices().then(setDevices, () => setDevices([])), []);
  useEffect(() => {
    load();
    navigator.mediaDevices?.addEventListener("devicechange", load);
    return () => navigator.mediaDevices?.removeEventListener("devicechange", load);
  }, [load]);
  return devices;
}

function DeviceSelect({ id, kind, value, onChange }: { id: string; kind: MediaDeviceKind; value: string; onChange: (id: string) => void }) {
  // Browsers hide names and ids until permission has been given once.
  const devices = useDevices().filter((d) => d.kind === kind && d.deviceId);
  return (
    <select id={id} value={value} onChange={(e) => onChange(e.target.value)} className={select} aria-describedby={`${id}-hint`}>
      <option value="">Browser default</option>
      {value && !devices.some((d) => d.deviceId === value) && <option value={value}>Saved device (not connected)</option>}
      {devices.map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || `Device ${i + 1}`}</option>)}
    </select>
  );
}

function Threshold({ id, label, hint, value, fallback, onChange }: { id: string; label: string; hint: string; value: number | null; fallback?: number; onChange: (value: number | null) => void }) {
  const shown = value ?? fallback;
  return (
    <Row id={id} label={label} hint={hint}>
      <div className="flex items-center gap-3">
        <input id={id} type="range" min={0} max={1} step={0.05} disabled={shown === undefined} value={shown ?? 0} aria-describedby={`${id}-hint`} onChange={(e) => onChange(Number(e.target.value))} className="w-32" />
        <span className="w-10 text-right font-mono tabular-nums">{shown?.toFixed(2) ?? "–"}</span>
        <Button size="sm" variant="ghost" disabled={value === null} onClick={() => onChange(null)}>Default</Button>
      </div>
    </Row>
  );
}

export function SettingsPage() {
  const s = settings.use();
  const defaults = useModels().data?.thresholds;
  const [confirm, setConfirm] = useState(false);
  return (
    <>
      <PageHeader title="Settings">Saved in this browser.</PageHeader>
      <div className="space-y-4">
        <Card>
          <CardTitle>Appearance</CardTitle>
          <Row id="theme" label="Theme"><select id="theme" value={s.theme} onChange={(e) => updateSettings({ theme: e.target.value === "light" ? "light" : "dark" })} className={select}><option value="dark">Dark</option><option value="light">Light</option></select></Row>
        </Card>
        <Card>
          <CardTitle>Devices</CardTitle>
          <Row id="camera" label="Camera" hint="Names appear after you have allowed access once."><DeviceSelect id="camera" kind="videoinput" value={s.cameraId} onChange={(cameraId) => updateSettings({ cameraId })} /></Row>
          <Row id="mic" label="Microphone" hint="Names appear after you have allowed access once."><DeviceSelect id="mic" kind="audioinput" value={s.micId} onChange={(micId) => updateSettings({ micId })} /></Row>
          <Row id="rate" label="Live readings per second" hint="How often the Face screen sends a frame.">
            <select id="rate" value={s.liveRate} onChange={(e) => updateSettings({ liveRate: Number(e.target.value) })} className={select} aria-describedby="rate-hint">{[1, 2, 3].map((r) => <option key={r} value={r}>{r}</option>)}</select>
          </Row>
          <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-4">
            <p className="text-muted">Consent: camera {s.consent.camera ? "given" : "not given"}, microphone {s.consent.microphone ? "given" : "not given"}.</p>
            <Button size="sm" disabled={!s.consent.camera && !s.consent.microphone} onClick={() => updateSettings({ consent: DEFAULTS.consent })}>Withdraw consent</Button>
          </div>
        </Card>
        <Card>
          <CardTitle>Thresholds</CardTitle>
          <Threshold id="uncertain" label="Uncertain below" hint="Below this probability, the label reads “uncertain”." value={s.thresholds.uncertain} fallback={defaults?.uncertain} onChange={(uncertain) => updateSettings({ thresholds: { ...s.thresholds, uncertain } })} />
          <Threshold id="disagreement" label="Disagreement above" hint="Above this divergence, Combined says the signals disagree." value={s.thresholds.disagreement} fallback={defaults?.disagreement} onChange={(disagreement) => updateSettings({ thresholds: { ...s.thresholds, disagreement } })} />
        </Card>
        <Card className="flex flex-wrap items-center justify-between gap-3">
          <div><h2 className="font-semibold">Clear data</h2><p className="text-muted">Deletes all results, settings and consent from this browser.</p></div>
          <Button variant="danger" onClick={() => setConfirm(true)}>Clear data</Button>
        </Card>
      </div>
      <Dialog open={confirm} onClose={() => setConfirm(false)} title="Clear all data?" description={<p>This removes your history, settings and consent from this browser. It cannot be undone.</p>}>
        <Button variant="ghost" onClick={() => setConfirm(false)}>Cancel</Button>
        <Button variant="danger" onClick={() => { history.set([]); settings.set(DEFAULTS); setConfirm(false); }}>Clear data</Button>
      </Dialog>
    </>
  );
}
