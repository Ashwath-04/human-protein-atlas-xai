"use client";

import { useState } from "react";

const SLOTS = ["var(--color-s1)", "var(--color-s2)", "var(--color-s3)"];

/** Vertical grouped bars for up to 3 series on a 0..1 scale (legend + selective labels). */
export default function GroupedBars({ groups, series, values, height = 220 }: {
  groups: string[];
  series: string[];
  /** values[series][group] */
  values: number[][];
  height?: number;
}) {
  const [hover, setHover] = useState<{ s: number; g: number } | null>(null);
  const W = 640, H = height, padL = 34, padB = 28, padT = 12;
  const plotW = W - padL - 8, plotH = H - padB - padT;
  const gw = plotW / groups.length;
  const bw = Math.min(44, (gw - 24) / series.length);
  const y = (v: number) => padT + plotH * (1 - v);

  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-4 text-xs text-ink-2">
        {series.map((s, i) => (
          <span key={s} className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm" style={{ background: SLOTS[i] }} /> {s}
          </span>
        ))}
      </div>
      <div className="relative">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Grouped bar chart">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t}>
              <line x1={padL} x2={W - 8} y1={y(t)} y2={y(t)} stroke="var(--color-line)" strokeWidth={1} />
              <text x={padL - 6} y={y(t) + 3} textAnchor="end" fontSize={10} fill="var(--color-muted)">{t.toFixed(2)}</text>
            </g>
          ))}
          {groups.map((g, gi) => {
            const x0 = padL + gi * gw + (gw - bw * series.length - 2 * (series.length - 1)) / 2;
            return (
              <g key={g}>
                {series.map((_, si) => {
                  const v = values[si][gi];
                  const x = x0 + si * (bw + 2);
                  const top = y(v);
                  const h = Math.max(0, padT + plotH - top);
                  const r = Math.min(4, h);
                  return (
                    <g key={si} onMouseEnter={() => setHover({ s: si, g: gi })} onMouseLeave={() => setHover(null)}>
                      <rect x={x - 1} y={padT} width={bw + 2} height={plotH} fill="transparent" />
                      <path
                        d={`M${x},${padT + plotH} V${top + r} q0,-${r} ${r},-${r} H${x + bw - r} q${r},0 ${r},${r} V${padT + plotH} Z`}
                        fill={SLOTS[si]}
                        opacity={hover && (hover.s !== si || hover.g !== gi) ? 0.45 : 1}
                      />
                      <text x={x + bw / 2} y={top - 5} textAnchor="middle" fontSize={10} fill="var(--color-ink-2)"
                        className="tabular-nums">{v.toFixed(3)}</text>
                    </g>
                  );
                })}
                <text x={padL + gi * gw + gw / 2} y={H - 8} textAnchor="middle" fontSize={11} fill="var(--color-ink-2)">{g}</text>
              </g>
            );
          })}
        </svg>
        {hover && (
          <div className="pointer-events-none absolute left-1/2 top-0 -translate-x-1/2 rounded-lg border border-line bg-bg px-3 py-2 text-xs shadow-xl">
            <span className="text-muted">{groups[hover.g]} · </span>
            <span className="text-ink">{series[hover.s]}: </span>
            <span className="font-mono">{values[hover.s][hover.g].toFixed(4)}</span>
          </div>
        )}
      </div>
    </div>
  );
}
