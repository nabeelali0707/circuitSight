"use client";

import { useState } from "react";

import { t } from "@/lib/i18n";
import type { Ambiguity } from "@/lib/types";

interface Props {
  questions: Ambiguity[];
  imageSrc: string | null;
  size: [number, number] | null;
  onSubmit: (answers: Record<string, string>) => Promise<void>;
}

// Server option codes -> what the student sees (codes are sent back unchanged).
const LABELS: Record<string, string> = {
  as_detected: "Yes, as marked",
  reversed: "No, the other way round",
  connected: "Connected ●",
  crossover: "Just crossing ╋",
  intentional: "Yes, left open on purpose",
  perception_miss: "No, it connects (you missed it)",
  switch_open: "Open (off)",
  switch_closed: "Closed (on)",
};

export const optionLabel = (o: string) => LABELS[o] ?? o.replace(/_/g, " ");

function Crop({ src, region, size }: { src: string; region: Ambiguity["region"]; size: [number, number] | null }) {
  const [x1, y1, x2, y2] = region;
  const pad = Math.max(30, (x2 - x1 + y2 - y1) * 0.4);
  const [w, h] = size ?? [x2 + pad, y2 + pad];
  const vx = Math.max(0, x1 - pad);
  const vy = Math.max(0, y1 - pad);
  return (
    <svg viewBox={`${vx} ${vy} ${x2 - x1 + 2 * pad} ${y2 - y1 + 2 * pad}`} className="h-40 w-full rounded-xl bg-white" aria-hidden>
      <image href={src} x={0} y={0} width={w} height={h} />
      <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke="#E69F00" strokeWidth={Math.max(2, pad / 15)} rx={4} />
    </svg>
  );
}

/** Human-in-the-loop questions (docs/10 §1.3): at most 3, with a zoomed crop each. */
export default function ConfirmSheet({ questions, imageSrc, size, onSubmit }: Props) {
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const complete = questions.slice(0, 3).every((q) => answers[q.id]?.trim());
  return (
    <div role="dialog" aria-modal="true" aria-labelledby="confirm-title" className="fixed inset-0 z-20 flex items-end bg-black/40">
      <section className="mx-auto max-h-[85dvh] w-full max-w-2xl overflow-y-auto rounded-t-3xl bg-background p-5 shadow-2xl">
        <h2 id="confirm-title" className="text-xl font-bold">{t("confirm.title")}</h2>
        <p className="mb-4 text-muted">{t("confirm.lead")}</p>
        <ol className="flex flex-col gap-5">
          {questions.slice(0, 3).map((q) => (
            <li key={q.id} className="flex flex-col gap-2">
              {imageSrc && <Crop src={imageSrc} region={q.region} size={size} />}
              <p className="font-medium">{q.question}</p>
              {q.options.length === 0 ? (
                <input
                  aria-label={q.question}
                  value={answers[q.id] ?? ""}
                  onChange={(e) => setAnswers({ ...answers, [q.id]: e.target.value })}
                  placeholder="e.g. 4k7, 9 V"
                  maxLength={20}
                  className="min-h-11 rounded-xl border border-line bg-card px-3 font-mono"
                />
              ) : (
              <div className="flex flex-wrap gap-2">
                {q.options.map((o) => (
                  <button
                    key={o}
                    aria-pressed={answers[q.id] === o}
                    className={`btn ${answers[q.id] === o ? "btn-primary" : "btn-ghost"}`}
                    onClick={() => setAnswers({ ...answers, [q.id]: o })}
                  >
                    {optionLabel(o)}
                  </button>
                ))}
              </div>
              )}
            </li>
          ))}
        </ol>
        <button
          className="btn btn-primary mt-5 w-full"
          disabled={!complete || busy}
          onClick={async () => {
            setBusy(true);
            try {
              await onSubmit(answers);
            } finally {
              setBusy(false);
            }
          }}
        >
          {t("confirm.send")}
        </button>
      </section>
    </div>
  );
}
