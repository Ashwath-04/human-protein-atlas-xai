"use client";

/* eslint-disable @next/next/no-img-element -- base64 data URLs returned by the API */
import { useState } from "react";
import InputPanel, { SampleTruth } from "@/components/InputPanel";
import { useInput } from "@/components/InputProvider";
import { Card, Notice, PageHeader } from "@/components/ui";
import { explain } from "@/lib/api";
import { CHANNEL_INFO, CHANNELS, CLASS_NAMES } from "@/lib/constants";
import type { ExplainResponse } from "@/lib/types";

const INFERNO = "linear-gradient(90deg,#000004,#1b0c41,#4a0c6b,#781c6d,#a52c60,#cf4446,#ed6925,#fb9b06,#fcffa4)";

function Tile({ src, caption, sub }: { src: string; caption: string; sub?: string }) {
  return (
    <figure>
      <img src={src} alt={caption} className="aspect-square w-full rounded-lg border border-line object-cover" />
      <figcaption className="mt-1.5 text-xs">
        <span className="text-ink">{caption}</span>
        {sub && <span className="text-muted"> · {sub}</span>}
      </figcaption>
    </figure>
  );
}

export default function ExplainPage() {
  const input = useInput();
  const [res, setRes] = useState<ExplainResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [cls, setCls] = useState<number | "auto">("auto");
  const [opacity, setOpacity] = useState(0.55);

  async function run(classIndex: number | "auto" = cls) {
    setBusy(true);
    setErr(null);
    try {
      setRes(await explain(input.toFormData(), classIndex === "auto" ? undefined : classIndex));
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const probs = res?.prediction.all_probabilities;
  const options = probs
    ? [...probs].sort((a, b) => b.probability - a.probability).map((p) => ({ id: p.class_id, text: `${p.label} (${(p.probability * 100).toFixed(1)}%)` }))
    : CLASS_NAMES.map((n, i) => ({ id: i, text: n }));

  return (
    <div>
      <PageHeader eyebrow="Explainability" title="Which regions influenced the prediction?">
        Grad-CAM weights the final convolutional feature maps by the gradient of one class score and keeps the
        positive evidence. Bright regions raised that class&apos;s score the most. This explains the model, not the
        biology.
      </PageHeader>

      <div className="grid gap-6 lg:grid-cols-[1fr_1.4fr]">
        <div className="space-y-4">
          <InputPanel />
          <div className="rounded-xl border border-line bg-panel p-4">
            <label htmlFor="cls" className="text-xs uppercase tracking-wider text-muted">Class to explain</label>
            <select id="cls" value={cls} onChange={(e) => setCls(e.target.value === "auto" ? "auto" : Number(e.target.value))}
              className="mt-2 w-full rounded-md border border-line bg-panel-2 px-3 py-2 text-sm text-ink">
              <option value="auto">Top predicted class (automatic)</option>
              {options.map((o) => <option key={o.id} value={o.id}>{o.text}</option>)}
            </select>
            <button type="button" onClick={() => run()} disabled={!input.ready || busy}
              className="mt-3 w-full rounded-lg bg-s1 px-4 py-2.5 text-sm font-medium text-white hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40">
              {busy ? "Computing Grad-CAM…" : input.ready ? "Explain" : "Load an image first"}
            </button>
          </div>
          {err && <Notice tone="warn" title="Request failed">{err}</Notice>}
        </div>

        <div className="space-y-4">
          {!res && !err && (
            <Card><p className="text-sm text-muted">The original image, its four channels, the Grad-CAM heatmap and the overlay appear here.</p></Card>
          )}
          {res && (
            <>
              {res.prediction.warnings.map((w) => <Notice key={w} tone="warn">{w}</Notice>)}
              <Card>
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div>
                    <p className="text-xs uppercase tracking-wider text-muted">Explaining</p>
                    <p className="text-xl font-semibold">{res.selected_class.label}</p>
                  </div>
                  <div className="text-right">
                    <p className="font-mono text-2xl tabular-nums">{(res.selected_class.probability * 100).toFixed(1)}%</p>
                    <p className={`text-xs ${res.selected_class.predicted ? "text-s3" : "text-muted"}`}>
                      {res.selected_class.predicted ? "✓ above" : "below"} threshold {res.selected_class.threshold.toFixed(2)}
                    </p>
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
                  <Tile src={res.images.original} caption="Original" sub="4-channel composite" />
                  <Tile src={res.images.heatmap} caption="Grad-CAM" sub={`${res.cam_resolution}×${res.cam_resolution} grid, upsampled`} />
                  <figure>
                    <div className="relative aspect-square overflow-hidden rounded-lg border border-line">
                      <img src={res.images.original} alt="" className="absolute inset-0 h-full w-full object-cover" />
                      <img src={res.images.heatmap} alt="Grad-CAM overlay" className="absolute inset-0 h-full w-full object-cover"
                        style={{ opacity }} />
                    </div>
                    <figcaption className="mt-1.5 flex items-center gap-2 text-xs">
                      <span className="text-ink">Overlay</span>
                      <input type="range" min={0} max={1} step={0.05} value={opacity}
                        onChange={(e) => setOpacity(Number(e.target.value))} aria-label="Heatmap opacity" className="flex-1 accent-[var(--color-s1)]" />
                    </figcaption>
                  </figure>
                </div>
                <div className="mt-3 flex items-center gap-3 text-xs text-muted">
                  <span>low</span>
                  <span className="h-2 flex-1 rounded-full" style={{ background: INFERNO }} />
                  <span>high contribution to the class score</span>
                </div>
              </Card>

              <Card title="Second view: gradient × input"
                subtitle="Pixel-level attribution for the same class, plus how much of the evidence came from each stain">
                <div className="grid gap-4 sm:grid-cols-[1fr_1.2fr]">
                  <Tile src={res.images.saliency_overlay} caption="Gradient × input" sub="smoothed, full resolution" />
                  <div>
                    <p className="mb-3 text-xs uppercase tracking-wider text-muted">Evidence by channel</p>
                    <ul className="space-y-3">
                      {CHANNELS.map((c) => {
                        const v = res.channel_attribution[c];
                        return (
                          <li key={c} className="grid grid-cols-[5.5rem_1fr_3rem] items-center gap-3 text-sm">
                            <span className="flex items-center gap-2">
                              <span className="h-2 w-2 rounded-full" style={{ background: CHANNEL_INFO[c].color }} />{c}
                            </span>
                            <span className="h-2.5 rounded-full bg-panel-2">
                              <span className="block h-full rounded-full" style={{ width: `${v * 100}%`, background: CHANNEL_INFO[c].color }} />
                            </span>
                            <span className="text-right font-mono text-xs tabular-nums text-ink-2">{(v * 100).toFixed(0)}%</span>
                          </li>
                        );
                      })}
                    </ul>
                    <p className="mt-4 text-xs leading-relaxed text-muted">
                      The green channel carries the protein being classified; red, blue and yellow are landmarks. A large
                      landmark share means the model leans on cell context (e.g. where the nucleus is) for this class.
                    </p>
                  </div>
                </div>
              </Card>

              <Card title="Channels" subtitle="What the network sees: four stains of the same cells">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {CHANNELS.map((c) => (
                    <Tile key={c} src={res.images.channels[c]} caption={c} sub={CHANNEL_INFO[c].stain} />
                  ))}
                </div>
              </Card>

              <Card title="Predicted labels" subtitle="Click a class to explain it instead">
                <ul className="divide-y divide-line text-sm">
                  {[...res.prediction.all_probabilities].sort((a, b) => b.probability - a.probability).slice(0, 8).map((p) => (
                    <li key={p.class_id}>
                      <button type="button" disabled={busy}
                        onClick={() => { setCls(p.class_id); run(p.class_id); }}
                        className={`flex w-full items-center gap-3 py-2 text-left hover:text-s1 ${p.class_id === res.selected_class.class_id ? "text-s1" : ""}`}>
                        <span className={`h-2 w-2 rounded-full ${p.predicted ? "bg-s1" : "bg-line"}`} />
                        <span className="flex-1">{p.label}</span>
                        <span className="font-mono text-xs tabular-nums text-ink-2">{(p.probability * 100).toFixed(1)}%</span>
                      </button>
                    </li>
                  ))}
                </ul>
                <div className="mt-3"><SampleTruth /></div>
              </Card>

              <Notice title="How to read this">{res.interpretation_note}</Notice>
              <p className="text-xs text-muted">{res.method} · {res.explain_ms} ms</p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
