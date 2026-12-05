"use client";

import { t } from "@/lib/i18n";
import { STAGES, type LiveState } from "@/lib/useAnalysis";

export default function ProgressRail({ live, timings, running }: { live: LiveState; timings: Record<string, number>; running: boolean }) {
  const current = running ? STAGES.find((s) => live.done[s] === undefined) : undefined;
  return (
    <ol className="flex gap-1 overflow-x-auto pb-1 text-xs" aria-label="Analysis steps">
      {STAGES.map((s) => {
        const done = live.done[s] !== undefined;
        const failed = live.failed[s];
        const ms = timings[s];
        return (
          <li
            key={s}
            aria-current={s === current ? "step" : undefined}
            className={`flex min-w-24 flex-1 flex-col rounded-lg border px-2 py-1.5 ${
              failed ? "border-amber-500 bg-amber-500/10" : done ? "border-emerald-600/50 bg-emerald-600/10" : s === current ? "border-accent" : "border-line opacity-60"
            }`}
          >
            <span className="font-semibold">
              {failed ? "⚠ " : done ? "✔ " : s === current ? "… " : ""}
              {t(`stage.${s}` as Parameters<typeof t>[0])}
            </span>
            <span className="font-mono text-muted">{ms !== undefined ? `${ms} ms` : done ? `+${live.done[s]} ms` : " "}</span>
          </li>
        );
      })}
    </ol>
  );
}
