"use client";

import Link from "next/link";
import { useState } from "react";
import BarList from "@/components/charts/BarList";
import InputPanel, { SampleTruth } from "@/components/InputPanel";
import { useInput } from "@/components/InputProvider";
import { Card, Notice, PageHeader } from "@/components/ui";
import { predict } from "@/lib/api";
import type { Prediction, PredictResponse } from "@/lib/types";

const MODE_LABEL = {
  hpa_4channel: "4-channel HPA set",
  packed_4channel: "packed 4-channel file",
  demo_rgb: "RGB demo mode",
} as const;

function probTooltip(p: Prediction) {
  return (
    <div className="space-y-0.5">
      <p className="font-medium text-ink">{p.label}</p>
      <p className="text-ink-2">probability <span className="font-mono">{p.probability.toFixed(3)}</span></p>
      <p className="text-ink-2">threshold <span className="font-mono">{p.threshold.toFixed(2)}</span></p>
      <p className={p.predicted ? "text-s3" : "text-muted"}>{p.predicted ? "✓ predicted" : "below threshold"}</p>
    </div>
  );
}

export default function PredictPage() {
  const input = useInput();
  const [res, setRes] = useState<PredictResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [showAll, setShowAll] = useState(false);

  async function run() {
    setBusy(true);
    setErr(null);
    try {
      setRes(await predict(input.toFormData()));
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const rows = res ? (showAll ? [...res.all_probabilities].sort((a, b) => b.probability - a.probability) : res.top_predictions) : [];

  return (
    <div>
      <PageHeader eyebrow="Prediction" title="Predict protein localization">
        Each of the 28 classes gets an independent probability (sigmoid, not softmax). A class is predicted when its
        probability reaches that class&apos;s decision threshold, which was tuned on validation data.
      </PageHeader>

      <div className="grid gap-6 lg:grid-cols-[1.1fr_1fr]">
        <div className="space-y-4">
          <InputPanel />
          <button type="button" onClick={run} disabled={!input.ready || busy}
            className="w-full rounded-lg bg-s1 px-4 py-2.5 text-sm font-medium text-white transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40">
            {busy ? "Running MobileNetV2…" : input.ready ? "Predict" : "Load all four channels or one image to predict"}
          </button>
          {err && <Notice tone="warn" title="Request failed">{err}</Notice>}
        </div>

        <div className="space-y-4">
          {!res && !err && (
            <Card>
              <p className="text-sm text-muted">Results appear here: predicted compartments, per-class confidence and the decision thresholds.</p>
            </Card>
          )}
          {res && (
            <>
              {res.warnings.map((w) => <Notice key={w} tone="warn">{w}</Notice>)}
              <Card title="Predicted localization"
                subtitle={`${MODE_LABEL[res.input_mode]} · ${res.image_size}px · ${res.threshold_strategy.replace("_", "-")} thresholds · ${res.inference_ms} ms`}>
                {res.predictions.length > 0 ? (
                  <ul className="flex flex-wrap gap-2">
                    {res.predictions.map((p) => (
                      <li key={p.class_id} className="rounded-full border border-s1/50 bg-s1/15 px-3 py-1 text-sm">
                        {p.label} <span className="ml-1 font-mono text-xs text-ink-2">{(p.probability * 100).toFixed(0)}%</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-sm text-ink-2">
                    No class reached its threshold. The most likely class is{" "}
                    <strong className="text-ink">{res.top_predictions[0].label}</strong> (
                    {(res.top_predictions[0].probability * 100).toFixed(0)}%).
                  </p>
                )}
                <div className="mt-3"><SampleTruth /></div>
              </Card>
              <Card title={showAll ? "All 28 classes" : "Top predictions"}>
                <BarList
                  rows={rows.map((p) => ({
                    key: p.class_id, label: p.label, value: p.probability, marker: p.threshold,
                    muted: !p.predicted, valueLabel: p.probability.toFixed(2), tooltip: probTooltip(p),
                  }))}
                  markerLabel="class decision threshold · blue = predicted"
                />
                <div className="mt-4 flex justify-between text-sm">
                  <button type="button" onClick={() => setShowAll(!showAll)} className="text-s1 hover:underline">
                    {showAll ? "Show top 5" : "Show all 28 classes"}
                  </button>
                  <Link href="/explain" className="text-s1 hover:underline">Explain with Grad-CAM →</Link>
                </div>
              </Card>
              <p className="text-xs text-muted">{res.disclaimer}</p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
