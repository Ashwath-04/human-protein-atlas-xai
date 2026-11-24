import type { ReactNode } from "react";

export function PageHeader({ eyebrow, title, children }: { eyebrow: string; title: string; children?: ReactNode }) {
  return (
    <header className="mb-8">
      <p className="text-xs font-medium uppercase tracking-[0.18em] text-s1">{eyebrow}</p>
      <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">{title}</h1>
      {children && <div className="mt-3 max-w-3xl text-ink-2 leading-relaxed">{children}</div>}
    </header>
  );
}

export function Card({ title, subtitle, children, className = "" }: {
  title?: string; subtitle?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`rounded-xl border border-line bg-panel p-5 ${className}`}>
      {title && <h2 className="text-base font-semibold">{title}</h2>}
      {subtitle && <p className="mt-1 text-sm text-muted">{subtitle}</p>}
      <div className={title || subtitle ? "mt-4" : ""}>{children}</div>
    </section>
  );
}

export function StatTile({ label, value, sub }: { label: string; value: string; sub?: ReactNode }) {
  return (
    <div className="rounded-xl border border-line bg-panel p-4">
      <p className="text-xs uppercase tracking-wider text-muted">{label}</p>
      <p className="mt-1 font-mono text-3xl font-semibold tabular-nums">{value}</p>
      {sub && <p className="mt-1 text-xs text-ink-2">{sub}</p>}
    </div>
  );
}

export function Notice({ tone = "info", title, children }: { tone?: "info" | "warn"; title?: string; children: ReactNode }) {
  const styles = tone === "warn"
    ? "border-warn/50 bg-warn/10 text-ink"
    : "border-s1/40 bg-s1/10 text-ink";
  return (
    <div role={tone === "warn" ? "alert" : "note"} className={`rounded-lg border px-4 py-3 text-sm ${styles}`}>
      <div className="flex gap-2">
        <span aria-hidden className={tone === "warn" ? "text-warn" : "text-s1"}>{tone === "warn" ? "⚠" : "ⓘ"}</span>
        <div>
          {title && <p className="font-semibold">{title}</p>}
          <div className="text-ink-2">{children}</div>
        </div>
      </div>
    </div>
  );
}

export function KeyValue({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="divide-y divide-line text-sm">
      {rows.map(([k, v]) => (
        <div key={k} className="flex justify-between gap-6 py-2">
          <dt className="text-muted">{k}</dt>
          <dd className="text-right font-mono text-ink">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function PendingResults({ what = "Metrics" }: { what?: string }) {
  return (
    <Notice title={`${what} pending`}>
      No trained model has been evaluated yet. Run <code className="font-mono">python -m training.train</code> and{" "}
      <code className="font-mono">python scripts/sync_frontend.py</code>; real numbers appear here. Nothing on this page is
      a placeholder estimate.
    </Notice>
  );
}
