import raw from "./data/results.json";
import type { Results } from "./types";

/** Evaluation results exported by scripts/sync_frontend.py (status "pending" until a model is trained). */
export const results = raw as unknown as Results;

export const hasResults = results.status !== "pending" && !!results.test;

export const fmt = (v: number | null | undefined, digits = 3) =>
  v === null || v === undefined || Number.isNaN(v) ? "n/a" : v.toFixed(digits);

export const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
