"use client";

/* eslint-disable @next/next/no-img-element -- object/data URLs, no optimization needed */
import { useEffect, useMemo, useRef, useState } from "react";
import { useInput } from "./InputProvider";
import { CHANNEL_INFO, CHANNELS, type ChannelName } from "@/lib/constants";
import type { Sample } from "@/lib/types";

function useObjectUrl(file: File | null | undefined) {
  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);
  return url;
}

function channelFromName(name: string): ChannelName | null {
  const n = name.toLowerCase();
  return CHANNELS.find((c) => new RegExp(`[_\\-.]${c}\\.(png|jpe?g|tiff?)$`).test(n)) ?? null;
}

function ChannelSlot({ channel }: { channel: ChannelName }) {
  const { channels, setChannel } = useInput();
  const file = channels[channel];
  const url = useObjectUrl(file);
  const info = CHANNEL_INFO[channel];
  const ref = useRef<HTMLInputElement>(null);
  return (
    <div className="flex flex-col gap-2">
      <button
        type="button"
        onClick={() => ref.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) setChannel(channel, f); }}
        className="group relative aspect-square overflow-hidden rounded-lg border border-dashed border-line bg-panel-2 transition-colors hover:border-ink-2"
        style={{ backgroundColor: url ? info.color : undefined }}
        aria-label={`Upload ${channel} channel`}
      >
        {url ? (
          <img src={url} alt={`${channel} channel`} className="h-full w-full object-cover mix-blend-multiply" />
        ) : (
          <span className="absolute inset-0 grid place-items-center p-2 text-center text-xs text-muted">
            Drop or click
          </span>
        )}
      </button>
      <input ref={ref} type="file" accept="image/*" hidden
        onChange={(e) => setChannel(channel, e.target.files?.[0] ?? null)} />
      <div className="text-xs leading-tight">
        <p className="flex items-center gap-1.5 font-medium">
          <span className="h-2 w-2 rounded-full" style={{ background: info.color }} />
          {channel}
        </p>
        <p className="text-muted">{info.stain}</p>
        {file && <p className="truncate font-mono text-[10px] text-ink-2" title={file.name}>{file.name}</p>}
      </div>
    </div>
  );
}

function Samples() {
  const { setChannels, sampleId } = useInput();
  const [samples, setSamples] = useState<Sample[] | null>(null);
  const [loading, setLoading] = useState<string | null>(null);
  useEffect(() => {
    fetch("/samples/samples.json").then((r) => r.json()).then(setSamples).catch(() => setSamples([]));
  }, []);
  if (!samples || samples.length === 0) return null;

  async function load(s: Sample) {
    setLoading(s.id);
    try {
      const entries = await Promise.all(CHANNELS.map(async (c) => {
        const blob = await (await fetch(`/samples/${s.id}/${c}.png`)).blob();
        return [c, new File([blob], `${s.id}_${c}.png`, { type: "image/png" })] as const;
      }));
      setChannels(Object.fromEntries(entries), s.id);
    } finally {
      setLoading(null);
    }
  }

  return (
    <div className="mt-5">
      <p className="mb-2 text-xs uppercase tracking-wider text-muted">Or try a held-out test image</p>
      <div className="flex flex-wrap gap-2">
        {samples.map((s) => (
          <button key={s.id} type="button" onClick={() => load(s)} title={`Ground truth: ${s.labels.join(", ")}`}
            className={`relative h-16 w-16 overflow-hidden rounded-md border-2 transition ${sampleId === s.id ? "border-s1" : "border-transparent hover:border-line"}`}>
            <img src={`/samples/${s.id}/thumb.png`} alt={`Sample ${s.labels.join(", ")}`} className="h-full w-full object-cover" />
            {loading === s.id && <span className="absolute inset-0 grid place-items-center bg-bg/70 text-xs">…</span>}
          </button>
        ))}
      </div>
    </div>
  );
}

export function SampleTruth() {
  const { sampleId } = useInput();
  const [labels, setLabels] = useState<string[] | null>(null);
  useEffect(() => {
    if (!sampleId) return;
    fetch("/samples/samples.json").then((r) => r.json())
      .then((s: Sample[]) => setLabels(s.find((x) => x.id === sampleId)?.labels ?? null)).catch(() => {});
  }, [sampleId]);
  if (!sampleId || !labels) return null;
  return (
    <p className="text-sm text-ink-2">
      Ground truth for this test sample: <span className="text-ink">{labels.join(", ")}</span>
    </p>
  );
}

export default function InputPanel() {
  const { kind, single, setSingle, setChannel, clear, channels } = useInput();
  const [tab, setTab] = useState<"channels" | "single">(single ? "single" : "channels");
  const multiRef = useRef<HTMLInputElement>(null);
  const singleRef = useRef<HTMLInputElement>(null);
  const [unmatched, setUnmatched] = useState<string[]>([]);
  const nChannels = CHANNELS.filter((c) => channels[c]).length;

  function assignMany(files: FileList | File[]) {
    const bad: string[] = [];
    Array.from(files).forEach((f) => {
      const c = channelFromName(f.name);
      if (c) setChannel(c, f);
      else bad.push(f.name);
    });
    setUnmatched(bad);
  }

  return (
    <div className="rounded-xl border border-line bg-panel p-5">
      <div className="mb-4 flex items-center justify-between gap-4">
        <div role="tablist" className="inline-flex rounded-lg bg-panel-2 p-1 text-sm">
          {([["channels", "4-channel HPA set"], ["single", "Single image"]] as const).map(([k, label]) => (
            <button key={k} role="tab" aria-selected={tab === k} type="button" onClick={() => setTab(k)}
              className={`rounded-md px-3 py-1.5 ${tab === k ? "bg-panel text-ink shadow" : "text-ink-2"}`}>
              {label}
            </button>
          ))}
        </div>
        {kind && <button type="button" onClick={clear} className="text-xs text-muted hover:text-ink">Clear</button>}
      </div>

      {tab === "channels" ? (
        <>
          <p className="mb-4 text-sm text-ink-2">
            Upload the four grayscale channel images of one field of view (Kaggle format{" "}
            <code className="font-mono text-xs">&lt;id&gt;_red.png</code>, …). Drop all four together and they are
            assigned by filename.
          </p>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            {CHANNELS.map((c) => <ChannelSlot key={c} channel={c} />)}
          </div>
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => { e.preventDefault(); assignMany(e.dataTransfer.files); }}
            className="mt-4 flex items-center justify-between gap-3 rounded-lg border border-dashed border-line px-4 py-3 text-sm text-muted"
          >
            <span>{nChannels}/4 channels loaded. Drop all files here, or</span>
            <button type="button" onClick={() => multiRef.current?.click()}
              className="rounded-md border border-line px-3 py-1 text-ink-2 hover:text-ink">select files</button>
            <input ref={multiRef} type="file" multiple accept="image/*" hidden
              onChange={(e) => e.target.files && assignMany(e.target.files)} />
          </div>
          {unmatched.length > 0 && (
            <p className="mt-2 text-xs text-warn">
              Could not tell the channel of: {unmatched.join(", ")}. Name files *_red / *_green / *_blue / *_yellow, or use the slots.
            </p>
          )}
          <Samples />
        </>
      ) : (
        <>
          <p className="mb-4 text-sm text-ink-2">
            <strong className="text-ink">Ordinary RGB image → demo mode.</strong> The model was trained on four separate
            microscopy channels. An RGB picture is mapped to red/green/blue and yellow is approximated, so results are
            illustrative only. A packed 4-channel <code className="font-mono text-xs">.npy</code> or an RGBA PNG (alpha =
            yellow) is treated as real 4-channel input.
          </p>
          <button type="button" onClick={() => singleRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) setSingle(f); }}
            className="w-full rounded-lg border border-dashed border-line bg-panel-2 px-4 py-10 text-sm text-muted hover:border-ink-2">
            {single ? <span className="font-mono text-ink">{single.name}</span> : "Drop an image or .npy, or click to choose"}
          </button>
          <input ref={singleRef} type="file" accept="image/*,.npy" hidden
            onChange={(e) => setSingle(e.target.files?.[0] ?? null)} />
        </>
      )}
    </div>
  );
}
