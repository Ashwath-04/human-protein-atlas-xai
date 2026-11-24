"use client";

import { useState } from "react";

const SLOTS = ["var(--color-s1)", "var(--color-s2)", "var(--color-s3)"];

/** Small multi-series line chart over epochs with a hover crosshair + tooltip. One y-axis. */
export default function LineChart({ x, series, yLabel, height = 200 }: {
  x: number[];
  series: { name: string; values: number[] }[];
  yLabel?: string;
  height?: number;
}) {
  const [hi, setHi] = useState<number | null>(null);
  if (x.length === 0) return null;
  const W = 520, H = height, padL = 40, padR = 12, padT = 10, padB = 26;
  const all = series.flatMap((s) => s.values);
  let lo = Math.min(...all), hiV = Math.max(...all);
  const span = hiV - lo || 1;
  lo = Math.max(0, lo - span * 0.1);
  hiV = hiV + span * 0.1;
  const sx = (i: number) => padL + (x.length === 1 ? 0.5 : i / (x.length - 1)) * (W - padL - padR);
  const sy = (v: number) => padT + (1 - (v - lo) / (hiV - lo)) * (H - padT - padB);
  const ticks = [0, 0.5, 1].map((t) => lo + t * (hiV - lo));

  return (
    <div>
      <div className="mb-2 flex flex-wrap gap-4 text-xs text-ink-2">
        {series.map((s, i) => (
          <span key={s.name} className="flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded" style={{ background: SLOTS[i] }} /> {s.name}
          </span>
        ))}
      </div>
      <div className="relative">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={yLabel ?? "line chart"}
          onMouseLeave={() => setHi(null)}
          onMouseMove={(e) => {
            const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
            const px = ((e.clientX - r.left) / r.width) * W;
            const i = Math.round(((px - padL) / (W - padL - padR)) * (x.length - 1));
            setHi(Math.max(0, Math.min(x.length - 1, i)));
          }}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={padL} x2={W - padR} y1={sy(t)} y2={sy(t)} stroke="var(--color-line)" />
              <text x={padL - 6} y={sy(t) + 3} fontSize={10} textAnchor="end" fill="var(--color-muted)">{t.toFixed(2)}</text>
            </g>
          ))}
          {x.map((v, i) => (i === 0 || i === x.length - 1 || x.length <= 12) && (
            <text key={v} x={sx(i)} y={H - 8} fontSize={10} textAnchor="middle" fill="var(--color-muted)">{v}</text>
          ))}
          {hi !== null && <line x1={sx(hi)} x2={sx(hi)} y1={padT} y2={H - padB} stroke="var(--color-muted)" />}
          {series.map((s, si) => (
            <g key={s.name}>
              <polyline fill="none" stroke={SLOTS[si]} strokeWidth={2} strokeLinejoin="round"
                points={s.values.map((v, i) => `${sx(i)},${sy(v)}`).join(" ")} />
              {hi !== null && (
                <circle cx={sx(hi)} cy={sy(s.values[hi])} r={4} fill={SLOTS[si]} stroke="var(--color-panel)" strokeWidth={2} />
              )}
            </g>
          ))}
        </svg>
        {hi !== null && (
          <div className="pointer-events-none absolute right-2 top-0 rounded-lg border border-line bg-bg px-3 py-2 text-xs shadow-xl">
            <p className="text-muted">epoch {x[hi]}</p>
            {series.map((s, si) => (
              <p key={s.name} className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full" style={{ background: SLOTS[si] }} />
                <span className="text-ink-2">{s.name}</span>
                <span className="ml-auto font-mono text-ink">{s.values[hi].toFixed(4)}</span>
              </p>
            ))}
          </div>
        )}
      </div>
      {yLabel && <p className="mt-1 text-xs text-muted">{yLabel}</p>}
    </div>
  );
}
