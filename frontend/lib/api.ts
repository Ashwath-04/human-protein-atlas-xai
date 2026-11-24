import { API_URL } from "./constants";
import type { ExplainResponse, Health, PredictResponse } from "./types";

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit, timeoutMs = 90_000): Promise<T> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { ...init, signal: ctrl.signal });
  } catch (e) {
    const aborted = e instanceof DOMException && e.name === "AbortError";
    throw new ApiError(
      aborted
        ? "The inference API did not respond in time. Free-tier hosts sleep when idle; retry in ~30 s."
        : `Cannot reach the inference API at ${API_URL}. Is the backend running?`,
      0,
    );
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {}
    throw new ApiError(detail, res.status);
  }
  return res.json() as Promise<T>;
}

export const getHealth = () => call<Health>("/health", undefined, 15_000);

export const predict = (form: FormData) => call<PredictResponse>("/predict", { method: "POST", body: form });

export const explain = (form: FormData, classIndex?: number) => {
  if (classIndex !== undefined) form.set("class_index", String(classIndex));
  return call<ExplainResponse>("/explain", { method: "POST", body: form });
};
