import { Card, KeyValue, Notice, PageHeader } from "@/components/ui";
import { CHANNEL_INFO, CHANNELS, CLASS_NAMES } from "@/lib/constants";
import { fmt, hasResults, results } from "@/lib/results";

/** Mirrors configs/config.yaml (full mode). Shown only until a real run's config is synced. */
const CONFIG_DEFAULTS = {
  run: { image_size: 224, epochs: 20, batch_size: 64, data_fraction: 1.0 },
  train: { optimizer: "adamw", lr: 0.001, weight_decay: 0.0001, scheduler: "onecycle", loss: "bce", amp: true, early_stopping_patience: 5, grad_accum_steps: 1 },
  augment: { flips_rot90: true, random_resized_crop: [0.75, 1.0], intensity_jitter: 0.15 },
};

const LAYERS: [string, string, string][] = [
  ["Input", "4 × S × S", "red, green, blue, yellow; per-channel standardized"],
  ["Conv 3×3, stride 2", "32 filters", "pretrained RGB weights + yellow = mean(red, green) filters"],
  ["17 inverted residual blocks", "16 → 320 ch", "depthwise-separable convs, linear bottlenecks (ImageNet init)"],
  ["Conv 1×1", "1280 ch, S/32", "Grad-CAM target layer"],
  ["Global average pool", "1280", ""],
  ["Dropout 0.2 + Linear", "28 logits", "new head"],
  ["Sigmoid", "28 probabilities", "independent per class (multi-label)"],
];

function show(v: unknown) {
  return Array.isArray(v) ? v.join(" – ") : String(v);
}

export default function ModelPage() {
  const cfg = results.train_config?.train ? results.train_config : CONFIG_DEFAULTS;
  const sel = hasResults ? results.test![results.selected_strategy!] : null;
  const th = results.thresholds;
  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Model" title="MobileNetV2, adapted to 4-channel microscopy">
        A lightweight ImageNet backbone (2.26 M parameters with this head) chosen so inference runs on a CPU at batch
        size 1. The first convolution is widened to accept the four HPA stains instead of collapsing them into RGB.
      </PageHeader>

      <div className="grid gap-4 md:grid-cols-3">
        <Card title="At a glance">
          <KeyValue rows={[
            ["Architecture", "MobileNetV2"],
            ["Classes", "28 (multi-label)"],
            ["Input channels", "4"],
            ["Input size", `${results.image_size ?? CONFIG_DEFAULTS.run.image_size} px`],
            ["Output", "sigmoid × 28"],
            ["Loss", show(cfg.train?.loss ?? "bce")],
            ["Parameters", "2,260,028"],
          ]} />
        </Card>
        <Card title="Input channels" className="md:col-span-2">
          <table className="w-full text-sm">
            <thead className="text-left text-xs uppercase tracking-wider text-muted">
              <tr><th className="pb-2">Channel</th><th className="pb-2">Stain</th><th className="pb-2">Role</th></tr>
            </thead>
            <tbody className="divide-y divide-line">
              {CHANNELS.map((c) => (
                <tr key={c}>
                  <td className="py-2"><span className="flex items-center gap-2 capitalize"><span className="h-2.5 w-2.5 rounded-full" style={{ background: CHANNEL_INFO[c].color }} />{c}</span></td>
                  <td className="py-2 text-ink-2">{CHANNEL_INFO[c].stain}</td>
                  <td className="py-2 text-ink-2">{CHANNEL_INFO[c].role}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>

      <Card title="Architecture">
        <ol className="space-y-2">
          {LAYERS.map(([name, shape, note], i) => (
            <li key={name} className="grid grid-cols-[2rem_1fr] gap-2 sm:grid-cols-[2rem_16rem_9rem_1fr]">
              <span className="font-mono text-xs text-muted">{i + 1}</span>
              <span className="font-medium">{name}</span>
              <span className="font-mono text-xs text-ink-2 sm:text-sm">{shape}</span>
              <span className="col-start-2 text-sm text-muted sm:col-start-auto">{note}</span>
            </li>
          ))}
        </ol>
      </Card>

      <div className="grid gap-4 md:grid-cols-2">
        <Card title="Training configuration"
          subtitle={results.train_config?.train ? `From run ${results.run_name}` : "Configured defaults (configs/config.yaml, full mode). Not yet run."}>
          <KeyValue rows={[
            ...Object.entries(cfg.run ?? {}).filter(([k]) => k !== "max_samples").map(([k, v]) => [k, show(v)] as [string, string]),
            ...["optimizer", "lr", "weight_decay", "scheduler", "loss", "amp", "grad_accum_steps", "early_stopping_patience"]
              .filter((k) => cfg.train && k in cfg.train).map((k) => [k, show(cfg.train![k as keyof typeof cfg.train])] as [string, string]),
            ...Object.entries(cfg.augment ?? {}).map(([k, v]) => [`augment.${k}`, show(v)] as [string, string]),
          ]} />
        </Card>
        <Card title="Evaluation summary" subtitle="Held-out test split; thresholds chosen on validation">
          {sel ? (
            <KeyValue rows={[
              ["Threshold strategy", results.selected_strategy!.replace("_", "-")],
              ["Macro F1", fmt(sel.macro_f1)],
              ["Micro F1", fmt(sel.micro_f1)],
              ["Samples F1", fmt(sel.samples_f1)],
              ["Exact match ratio", fmt(sel.exact_match_ratio)],
              ["Macro ROC AUC", fmt(sel.macro_roc_auc)],
              ["Test-time augmentation", results.tta ? "8 dihedral transforms" : "off"],
              ["Split train / val / test", results.split_counts ? `${results.split_counts.train} / ${results.split_counts.val} / ${results.split_counts.test}` : "n/a"],
            ]} />
          ) : (
            <Notice title="Pending">Metrics appear after training and <code className="font-mono">scripts/sync_frontend.py</code>.</Notice>
          )}
        </Card>
      </div>

      {th && (
        <Card title="Decision thresholds" subtitle={`Global optimum on validation: ${th.global.toFixed(2)}. Per-class values below (classes with < 3 validation positives use the global value).`}>
          <div className="grid gap-x-8 gap-y-1 text-sm sm:grid-cols-2 lg:grid-cols-3">
            {CLASS_NAMES.map((c) => (
              <div key={c} className="flex justify-between border-b border-line py-1">
                <span className="text-ink-2">{c}</span>
                <span className="font-mono tabular-nums">{th.per_class[c]?.toFixed(2)}</span>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
