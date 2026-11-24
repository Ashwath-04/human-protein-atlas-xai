"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { getHealth } from "@/lib/api";
import type { Health } from "@/lib/types";

const LINKS = [
  { href: "/", label: "Home" },
  { href: "/predict", label: "Predict" },
  { href: "/explain", label: "Explain" },
  { href: "/model", label: "Model" },
  { href: "/performance", label: "Performance" },
];

function ApiStatus() {
  const [health, setHealth] = useState<Health | null | "error">(null);
  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth("error"));
  }, []);
  const [dot, text] =
    health === null ? ["bg-muted animate-pulse", "API: checking"]
    : health === "error" ? ["bg-bad", "API offline"]
    : !health.model_loaded ? ["bg-warn", "API: no model"]
    : !health.model_trained ? ["bg-warn", "API: untrained model"]
    : ["bg-s3", "API online"];
  return (
    <span className="flex items-center gap-2 text-xs text-ink-2" title="Status of the FastAPI inference backend">
      <span className={`h-2 w-2 rounded-full ${dot}`} />
      {text}
    </span>
  );
}

export default function Nav() {
  const path = usePathname();
  return (
    <nav className="sticky top-0 z-20 border-b border-line bg-bg/85 backdrop-blur">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
        <Link href="/" className="flex items-center gap-2 font-semibold">
          <span aria-hidden className="grid grid-cols-2 gap-0.5">
            <span className="h-2 w-2 rounded-sm bg-ch-red" />
            <span className="h-2 w-2 rounded-sm bg-ch-green" />
            <span className="h-2 w-2 rounded-sm bg-ch-blue" />
            <span className="h-2 w-2 rounded-sm bg-ch-yellow" />
          </span>
          HPA&nbsp;XAI
        </Link>
        <ul className="flex flex-wrap gap-1 text-sm">
          {LINKS.map((l) => {
            const active = l.href === "/" ? path === "/" : path.startsWith(l.href);
            return (
              <li key={l.href}>
                <Link
                  href={l.href}
                  className={`rounded-md px-3 py-1.5 transition-colors ${active ? "bg-panel-2 text-ink" : "text-ink-2 hover:text-ink"}`}
                >
                  {l.label}
                </Link>
              </li>
            );
          })}
        </ul>
        <div className="ml-auto"><ApiStatus /></div>
      </div>
    </nav>
  );
}
