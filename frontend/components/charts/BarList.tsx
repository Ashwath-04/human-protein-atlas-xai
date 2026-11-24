import type { ReactNode } from "react";

export interface BarRow {
  key: string | number;
  label: string;
  value: number;
  /** optional vertical tick, e.g. a decision threshold (same 0..max scale) */
  marker?: number;
  /** de-emphasized rows render in a neutral tone */
  muted?: boolean;
  /** text after the bar, defaults to value.toFixed(2) */
  valueLabel?: string;
  tooltip?: ReactNode;
}

/**
 * Horizontal bar list: one series, slot-1 colour, thin rounded bars on a recessive track.
 * Hover (or focus) a row for its tooltip.
 */
export default function BarList({ rows, max = 1, markerLabel, labelWidth = "w-44" }: {
  rows: BarRow[]; max?: number; markerLabel?: string; labelWidth?: string;
}) {
  return (
    <div>
      <ul className="space-y-1">
        {rows.map((r) => {
          const w = Math.max(0, Math.min(1, r.value / max)) * 100;
          return (
            <li key={r.key} tabIndex={0}
              className="group relative grid grid-cols-[auto_1fr_3.5rem] items-center gap-3 rounded-md px-1 py-1 outline-none hover:bg-panel-2 focus:bg-panel-2">
              <span className={`${labelWidth} truncate text-sm ${r.muted ? "text-muted" : "text-ink"}`} title={r.label}>
                {r.label}
              </span>
              <span className="relative h-2.5 rounded-full bg-panel-2 group-hover:bg-line">
                <span className={`absolute inset-y-0 left-0 rounded-full ${r.muted ? "bg-muted/60" : "bg-s1"}`}
                  style={{ width: `${w}%` }} />
                {r.marker !== undefined && (
                  <span aria-hidden className="absolute -inset-y-1 w-0.5 rounded bg-ink"
                    style={{ left: `calc(${Math.min(1, r.marker / max) * 100}% - 1px)` }} />
                )}
              </span>
              <span className="text-right font-mono text-xs tabular-nums text-ink-2">
                {r.valueLabel ?? r.value.toFixed(2)}
              </span>
              {r.tooltip && (
                <div role="tooltip"
                  className="pointer-events-none absolute right-16 top-full z-10 mt-1 hidden min-w-48 rounded-lg border border-line bg-bg px-3 py-2 text-xs shadow-xl group-hover:block group-focus:block">
                  {r.tooltip}
                </div>
              )}
            </li>
          );
        })}
      </ul>
      {markerLabel && (
        <p className="mt-3 flex items-center gap-2 text-xs text-muted">
          <span className="inline-block h-3 w-0.5 rounded bg-ink" /> {markerLabel}
        </p>
      )}
    </div>
  );
}
