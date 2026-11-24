import Link from "next/link";
import { Card, Notice, StatTile } from "@/components/ui";
import { CHANNEL_INFO, CHANNELS, DISCLAIMER, RESUME_TARGET_MACRO_F1 } from "@/lib/constants";
import { fmt, hasResults, results } from "@/lib/results";

const PIPELINE = [
  ["4-channel load", "red · green · blue · yellow PNGs per field of view"],
  ["Validate", "all channels present, same size, decodable"],
  ["Resize + normalize", "per-channel mean/std from the training split"],
  ["Augment", "flips, 90° rotations, crops, intensity jitter"],
  ["MobileNetV2", "first conv widened to 4 channels, 28 sigmoid outputs"],
  ["Thresholds", "per-class or global, tuned on validation only"],
  ["Grad-CAM", "class-specific spatial evidence map"],
];

export default function Home() {
  const sel = hasResults ? results.test![results.selected_strategy!] : null;
  return (
    <div className="space-y-12">
      <section className="grid items-center gap-10 lg:grid-cols-[1.3fr_1fr]">
        <div>
          <p className="text-xs font-medium uppercase tracking-[0.18em] text-s1">Computer vision · Explainable AI</p>
          <h1 className="mt-3 text-4xl font-semibold leading-tight tracking-tight sm:text-5xl">
            Where in the cell is this protein?
          </h1>
          <p className="mt-4 max-w-xl text-lg leading-relaxed text-ink-2">
            A MobileNetV2 trained on Human Protein Atlas confocal microscopy predicts which of{" "}
            <strong className="text-ink">28 subcellular compartments</strong> a protein localizes to. An image can carry
            several labels at once, and Grad-CAM shows which regions drove each prediction.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Link href="/predict" className="rounded-lg bg-s1 px-4 py-2 text-sm font-medium text-white hover:opacity-90">
              Run a prediction
            </Link>
            <Link href="/explain" className="rounded-lg border border-line px-4 py-2 text-sm text-ink-2 hover:text-ink">
              See Grad-CAM
            </Link>
          </div>
        </div>
        <div className="grid grid-cols-2 gap-3">
          {CHANNELS.map((c) => (
            <div key={c} className="rounded-xl border border-line bg-panel p-4">
              <span className="block h-1.5 w-10 rounded-full" style={{ background: CHANNEL_INFO[c].color }} />
              <p className="mt-3 text-sm font-semibold capitalize">{c}</p>
              <p className="text-sm text-ink-2">{CHANNEL_INFO[c].stain}</p>
              <p className="mt-1 text-xs text-muted">{CHANNEL_INFO[c].role}</p>
            </div>
          ))}
        </div>
      </section>

      <section>
        <h2 className="mb-4 text-lg font-semibold">Headline result</h2>
        {sel ? (
          <div className="grid gap-3 sm:grid-cols-4">
            <StatTile label="Macro F1 (test)" value={fmt(sel.macro_f1)}
              sub={`${results.selected_strategy === "per_class" ? "per-class" : "global"} thresholds · resume target ≈ ${RESUME_TARGET_MACRO_F1}`} />
            <StatTile label="Micro F1 (test)" value={fmt(sel.micro_f1)} />
            <StatTile label="Macro F1 at fixed 0.5" value={fmt(results.test!["fixed_0.5"].macro_f1)} sub="naive baseline threshold" />
            <StatTile label="Test images" value={String(sel.n_samples)} sub={`${results.mode} mode, ${results.image_size}px`} />
          </div>
        ) : (
          <Notice title="Model not trained yet">
            The pipeline, API and site are built and tested. Real metrics appear here once a model has been trained on
            the Kaggle data. No number is shown until it is measured.
          </Notice>
        )}
        {results.status === "synthetic" && (
          <div className="mt-3"><Notice tone="warn">These metrics come from a smoke-test run on synthetic data, not HPA images.</Notice></div>
        )}
      </section>

      <section>
        <h2 className="mb-4 text-lg font-semibold">Pipeline</h2>
        <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {PIPELINE.map(([t, d], i) => (
            <li key={t} className="rounded-xl border border-line bg-panel p-4">
              <p className="font-mono text-xs text-muted">{String(i + 1).padStart(2, "0")}</p>
              <p className="mt-1 font-medium">{t}</p>
              <p className="mt-1 text-sm text-ink-2">{d}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="grid gap-4 md:grid-cols-2">
        <Card title="Dataset">
          <ul className="space-y-2 text-sm text-ink-2">
            <li>Kaggle <em>Human Protein Atlas Image Classification</em> (2018): 31,072 labelled training fields of view, 512×512 px.</li>
            <li>Four stains per image; the <span className="text-ch-green">green</span> channel is the protein of interest, the others are cellular landmarks.</li>
            <li>28 classes with heavy imbalance: Nucleoplasm appears in ~40% of images, Rods &amp; rings in fewer than 0.1%.</li>
            <li>Split: train / validation / test, stratified on all labels, with near-duplicate images grouped so they never straddle splits.</li>
          </ul>
        </Card>
        <Card title="Model">
          <ul className="space-y-2 text-sm text-ink-2">
            <li>MobileNetV2 (2.26 M parameters with the 28-way head), ImageNet initialization.</li>
            <li>First convolution widened to 4 inputs; the yellow filter starts as the mean of the pretrained red and green filters.</li>
            <li>28 independent sigmoid outputs trained with binary cross-entropy (multi-label, not softmax).</li>
            <li>CPU inference at batch size 1 behind a FastAPI service; Grad-CAM on the last conv block.</li>
          </ul>
        </Card>
      </section>

      <Notice title="Scientific disclaimer">{DISCLAIMER}</Notice>
    </div>
  );
}
