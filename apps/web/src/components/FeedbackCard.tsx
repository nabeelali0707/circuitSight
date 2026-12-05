"use client";

import { useState } from "react";

import { t } from "@/lib/i18n";
import { SEVERITY } from "@/lib/palette";
import type { FeedbackMessage, Violation } from "@/lib/types";

function fmt(v: unknown): string {
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toPrecision(3);
  if (Array.isArray(v)) return v.map(fmt).join(", ");
  if (v && typeof v === "object") return JSON.stringify(v);
  return String(v);
}

interface Props {
  violation: Violation;
  message?: FeedbackMessage;
  onHover: (ids: string[]) => void;
  onTutor: (violationId: string) => void;
}

/** One violation. Text comes from the verbalizer; numbers shown come only from `evidence`. */
export default function FeedbackCard({ violation, message, onHover, onTutor }: Props) {
  const [why, setWhy] = useState(false);
  const sev = SEVERITY[violation.severity];
  return (
    <article
      className="rounded-2xl border border-line bg-card p-4"
      style={{ borderLeft: `6px solid ${sev.color}` }}
      onMouseEnter={() => onHover(violation.components)}
      onMouseLeave={() => onHover([])}
      onFocus={() => onHover(violation.components)}
      onBlur={() => onHover([])}
      tabIndex={0}
    >
      <header className="flex items-start gap-2">
        <span aria-hidden style={{ color: sev.color }} className="text-lg leading-6">{sev.icon}</span>
        <div className="flex-1">
          <h3 className="font-semibold">
            <span className="sr-only">{sev.label}: </span>
            {message?.title ?? violation.check_id}
          </h3>
          <p className="text-xs text-muted">
            {violation.components.join(", ")} · {violation.id}
          </p>
        </div>
      </header>
      {message && <p className="mt-2">{message.explanation}</p>}
      <details className="mt-3 text-sm">
        <summary className="cursor-pointer font-medium">{t("feedback.evidence")}</summary>
        <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 font-mono text-xs">
          {Object.entries(violation.evidence).map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-muted">{k}</dt>
              <dd>{fmt(v)}</dd>
            </div>
          ))}
        </dl>
      </details>
      <div className="mt-3 flex flex-wrap gap-3 text-sm">
        <button className="underline" onClick={() => setWhy(!why)} aria-expanded={why}>
          {t("feedback.why")}
        </button>
        {violation.severity !== "info" && (
          <button className="underline" onClick={() => onTutor(violation.id)}>
            {t("feedback.tutor")}
          </button>
        )}
      </div>
      {why && (
        <p className="mt-2 rounded-lg bg-background p-2 text-sm text-muted">
          This comes from the rule <code>{violation.check_id}</code>
          {message?.concept ? ` (${message.concept})` : ""}. It was found by the{" "}
          {violation.source === "simulation" ? "circuit simulation" : violation.source === "claim" ? "comparison with your prediction" : "structure check"}, not guessed.
        </p>
      )}
    </article>
  );
}
