import BarList from "@/components/charts/BarList";
import GroupedBars from "@/components/charts/GroupedBars";
import LineChart from "@/components/charts/LineChart";
import { Card, Notice, PageHeader, PendingResults, StatTile } from "@/components/ui";
import { RESUME_TARGET_MACRO_F1 } from "@/lib/constants";
import { fmt, hasResults, results } from "@/lib/results";

/** blue sequential ramp (light→dark) for the outcome table, 0..1 */
const RAMP = ["#1d1e22", "#104281", "#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#5598e7", "#6da7ec"];
const cell = (v: number) => ({
  background: RAMP[Math.min(RAMP.length - 1, Math.max(0, Math.round(v * (RAMP.length - 1))))],
  color: v > 0.8 ? "var(--color-bg)" : "var(--color-ink)",
});

export default function PerformancePage() {
  if (!hasResults) {
    return (
      <div>
        <PageHeader eyebrow="Performance" title="Evaluation" />
        <PendingResults />
      </div>
    );
  }
  const strat = results.selected_strategy!;
  const t = results.test!;
  const sel = t[strat];
  const perClass = [...results.test_per_class!].sort((a, b) => b.f1 - a.f1);
  const history = results.history ?? [];
  const gap = sel.macro_f1 - RESUME_TARGET_MACRO_F1;
  const ds = results.dataset;

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Performance" title="Multi-label evaluation on held-out test data">
        Run <span className="font-mono text-sm">{results.run_name}</span> ({results.mode} mode, {results.image_size}px,
        best epoch {results.checkpoint_epoch}). Model selection and thresholds used the validation split only; the test
        split ({sel.n_samples} images) was scored once. Macro F1 is the primary metric because it weights rare
        compartments equally with common ones.
      </PageHeader>

      {results.status === "synthetic" && <Notice tone="warn">These numbers come from synthetic smoke-test data, not HPA images.</Notice>}

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile label="Macro F1" value={fmt(sel.macro_f1)} sub={`${strat.replace("_", "-")} thresholds`} />
        <StatTile label="Micro F1" value={fmt(sel.micro_f1)} sub="pooled over all labels" />
        <StatTile label="Samples F1" value={fmt(sel.samples_f1)} sub="mean per-image F1" />
        <StatTile label="Exact match" value={fmt(sel.exact_match_ratio)} sub="all 28 labels correct" />
      </div>

      <Notice title={`Resume claim check: macro F1 ≈ ${RESUME_TARGET_MACRO_F1}`}>
        Measured test macro F1 is <strong className="text-ink">{fmt(sel.macro_f1)}</strong>
        {gap >= 0 ? `, which meets the claim (+${gap.toFixed(3)}).` : `, ${Math.abs(gap).toFixed(3)} below the claim.`}{" "}
        Macro F1 over the {sel.n_classes_present} classes present in the test split is {fmt(sel.macro_f1_present)}.
      </Notice>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Threshold strategy" subtitle="Same model and predictions; only the decision thresholds differ.">
          <GroupedBars
            groups={["Macro F1", "Micro F1", "Samples F1"]}
            series={["fixed 0.5", `global ${results.thresholds!.global.toFixed(2)}`, "per-class"]}
            values={(["fixed_0.5", "global", "per_class"] as const).map((s) => [t[s].macro_f1, t[s].micro_f1, t[s].samples_f1])}
          />
        </Card>
        <Card title="Training curves" subtitle="Validation macro F1 per epoch (selection metric: best global threshold)">
          <LineChart
            x={history.map((h) => h.epoch)}
            series={[
              { name: "val macro F1 @0.5", values: history.map((h) => h["val_macro_f1@0.5"]) },
              { name: "val macro F1 @best global t", values: history.map((h) => h["val_macro_f1@best_global"]) },
            ]}
          />
          <div className="mt-4">
            <LineChart
              x={history.map((h) => h.epoch)}
              series={[
                { name: "train loss", values: history.map((h) => h.train_loss) },
                { name: "val BCE", values: history.map((h) => h.val_bce) },
              ]}
              height={160}
            />
          </div>
        </Card>
      </div>

      <div className="grid gap-4 lg:grid-cols-[1.1fr_1fr]">
        <Card title="Per-class F1 (test)" subtitle="Sorted; n = positives in the test split. Hover a row for precision and recall.">
          <BarList labelWidth="w-48"
            rows={perClass.map((r) => ({
              key: r.class_id, label: `${r.class} (${r.support})`, value: r.f1,
              tooltip: (
                <div className="space-y-0.5">
                  <p className="font-medium text-ink">{r.class}</p>
                  <p className="text-ink-2">precision <span className="font-mono">{r.precision.toFixed(3)}</span> · recall <span className="font-mono">{r.recall.toFixed(3)}</span></p>
                  <p className="text-ink-2">TP {r.tp} · FP {r.fp} · FN {r.fn}</p>
                  {r.roc_auc !== undefined && <p className="text-ink-2">ROC AUC <span className="font-mono">{r.roc_auc.toFixed(3)}</span></p>}
                </div>
              ),
            }))} />
        </Card>
        <Card title="Per-class outcomes" subtitle="One-vs-rest counts on test. Cell shade = rate (darker blue = lower).">
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-left text-muted">
                <tr>
                  <th className="pb-2 font-normal">Class</th>
                  <th className="pb-2 text-right font-normal">TP</th>
                  <th className="pb-2 text-right font-normal">FN</th>
                  <th className="pb-2 text-right font-normal">FP</th>
                  <th className="pb-2 text-center font-normal">Recall</th>
                  <th className="pb-2 text-center font-normal">Precision</th>
                </tr>
              </thead>
              <tbody>
                {[...results.test_per_class!].map((r) => (
                  <tr key={r.class_id} className="border-t border-line">
                    <td className="py-1 pr-2 text-ink-2">{r.class}</td>
                    <td className="py-1 text-right font-mono tabular-nums">{r.tp}</td>
                    <td className="py-1 text-right font-mono tabular-nums">{r.fn}</td>
                    <td className="py-1 text-right font-mono tabular-nums">{r.fp}</td>
                    <td className="px-1 py-0.5"><span className="block rounded px-2 py-0.5 text-center font-mono" style={cell(r.recall)}>{r.recall.toFixed(2)}</span></td>
                    <td className="px-1 py-0.5"><span className="block rounded px-2 py-0.5 text-center font-mono" style={cell(r.precision)}>{r.precision.toFixed(2)}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      {ds && (
        <Card title="Label distribution" subtitle={`${ds.n_images.toLocaleString()} images used · ${ds.mean_labels_per_image.toFixed(2)} labels per image on average · most/least frequent class ratio ${ds.imbalance_ratio_max_min}× · ${ds.duplicates.rows_merged} near-duplicate images grouped before splitting`}>
          <BarList labelWidth="w-48" max={Math.max(...Object.values(ds.class_counts))}
            rows={Object.entries(ds.class_counts).sort((a, b) => b[1] - a[1]).map(([c, n]) => ({
              key: c, label: c, value: n, valueLabel: n.toLocaleString(),
            }))} />
        </Card>
      )}

      <Card title="All metrics by strategy (test)">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted">
              <tr><th className="pb-2 font-normal">Metric</th><th className="pb-2 text-right font-normal">fixed 0.5</th><th className="pb-2 text-right font-normal">global</th><th className="pb-2 text-right font-normal">per-class</th></tr>
            </thead>
            <tbody>
              {(["macro_f1", "macro_f1_present", "micro_f1", "samples_f1", "macro_precision", "macro_recall", "micro_precision", "micro_recall", "exact_match_ratio", "hamming_loss", "macro_roc_auc", "macro_average_precision"] as const).map((k) => (
                <tr key={k} className="border-t border-line">
                  <td className="py-1.5 text-ink-2">{k.replaceAll("_", " ")}</td>
                  {(["fixed_0.5", "global", "per_class"] as const).map((s) => (
                    <td key={s} className={`py-1.5 text-right font-mono tabular-nums ${s === strat ? "text-ink" : "text-ink-2"}`}>{fmt(t[s][k] as number | null, 4)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-muted">Macro ROC AUC and average precision are threshold-free, so they match across columns.</p>
      </Card>
    </div>
  );
}
