"use client";

import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";
import { CHANNELS, type ChannelName } from "@/lib/constants";

type ChannelFiles = Partial<Record<ChannelName, File>>;

interface InputState {
  channels: ChannelFiles;
  single: File | null;
  sampleId: string | null;
  setChannel: (c: ChannelName, f: File | null) => void;
  setChannels: (files: ChannelFiles, sampleId?: string | null) => void;
  setSingle: (f: File | null) => void;
  clear: () => void;
  ready: boolean;
  kind: "channels" | "single" | null;
  toFormData: () => FormData;
}

const Ctx = createContext<InputState | null>(null);

/** Keeps the uploaded image set in memory so Predict and Explain share it. */
export function InputProvider({ children }: { children: ReactNode }) {
  const [channels, setChannelsState] = useState<ChannelFiles>({});
  const [single, setSingleState] = useState<File | null>(null);
  const [sampleId, setSampleId] = useState<string | null>(null);

  const setChannel = useCallback((c: ChannelName, f: File | null) => {
    setSingleState(null);
    setSampleId(null);
    setChannelsState((prev) => {
      const next = { ...prev };
      if (f) next[c] = f;
      else delete next[c];
      return next;
    });
  }, []);

  const setChannels = useCallback((files: ChannelFiles, id: string | null = null) => {
    setSingleState(null);
    setChannelsState(files);
    setSampleId(id);
  }, []);

  const setSingle = useCallback((f: File | null) => {
    setChannelsState({});
    setSampleId(null);
    setSingleState(f);
  }, []);

  const clear = useCallback(() => {
    setChannelsState({});
    setSingleState(null);
    setSampleId(null);
  }, []);

  const value = useMemo<InputState>(() => {
    const allChannels = CHANNELS.every((c) => channels[c]);
    const kind = allChannels ? "channels" : single ? "single" : null;
    return {
      channels, single, sampleId, setChannel, setChannels, setSingle, clear,
      ready: kind !== null,
      kind,
      toFormData: () => {
        const form = new FormData();
        if (allChannels) CHANNELS.forEach((c) => form.append(c, channels[c]!));
        else if (single) form.append("image", single);
        return form;
      },
    };
  }, [channels, single, sampleId, setChannel, setChannels, setSingle, clear]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useInput() {
  const v = useContext(Ctx);
  if (!v) throw new Error("useInput must be used inside InputProvider");
  return v;
}
