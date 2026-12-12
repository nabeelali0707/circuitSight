"use client";

import { useEffect, useRef, useState } from "react";

import { tutor } from "@/lib/api";
import { t } from "@/lib/i18n";
import type { TutorOut } from "@/lib/types";

interface Turn { role: "tutor" | "student"; text: string }

interface Props {
  sid: string;
  onRedraw: () => void;
  onFocusViolation: (violationId: string | null) => void;
}

/** Socratic tutor (docs/10 §1.4). Hints come from the server, which validates them. */
export default function TutorPanel({ sid, onRedraw, onFocusViolation }: Props) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [state, setState] = useState<TutorOut | null>(null);
  const [draft, setDraft] = useState("");
  const [typing, setTyping] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const opened = useRef(false);

  async function send(text: string) {
    setBusy(true);
    setError(null);
    if (text) setTurns((ts) => [...ts, { role: "student", text }]);
    try {
      const out = await tutor(sid, text);
      setState(out);
      onFocusViolation(out.violation_id);
      setTurns((ts) => [...ts, { role: "tutor", text: out.reply }]);
    } catch (e) {
      setError(e instanceof Error ? e.message : t("state.error"));
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    if (opened.current) return;
    opened.current = true;
    void send("");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const level = state?.hint_level ?? 0;
  return (
    <section className="flex flex-col gap-3 rounded-2xl border border-line bg-card p-4" aria-live="polite">
      <header className="flex items-center justify-between">
        <h2 className="font-bold">{t("tutor.title")}</h2>
        <span className="flex gap-1" aria-label={`Hint level ${level} of 4`}>
          {[1, 2, 3, 4].map((i) => (
            <span key={i} className={`h-2.5 w-2.5 rounded-full ${i <= level ? "bg-accent" : "bg-line"}`} />
          ))}
        </span>
      </header>
      <ol className="flex max-h-72 flex-col gap-2 overflow-y-auto">
        {turns.map((tr, i) => (
          <li
            key={i}
            className={`max-w-[85%] rounded-2xl px-3 py-2 ${tr.role === "tutor" ? "self-start bg-background" : "self-end bg-accent text-on-accent"}`}
          >
            {tr.text}
          </li>
        ))}
      </ol>
      {error && <p role="alert" className="text-sm text-red-700 dark:text-red-400">{error}</p>}
      {typing && (
        <form
          className="flex gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            if (draft.trim()) void send(draft.trim());
            setDraft("");
            setTyping(false);
          }}
        >
          <input
            autoFocus
            value={draft}
            maxLength={2000}
            onChange={(e) => setDraft(e.target.value)}
            placeholder={t("tutor.placeholder")}
            className="min-h-11 flex-1 rounded-xl border border-line bg-background px-3"
          />
          <button className="btn btn-primary" disabled={busy}>→</button>
        </form>
      )}
      {!state?.done && (
        <div className="flex flex-wrap gap-2">
          <button className="btn btn-ghost" disabled={busy} onClick={() => setTyping(true)}>{t("tutor.know")}</button>
          <button className="btn btn-ghost" disabled={busy} onClick={() => void send("I'm not sure yet. Can I have a hint?")}>
            {t("tutor.hint")}
          </button>
          <button className="btn btn-ghost" disabled={busy || level < 3} onClick={() => void send("show me the answer")}>
            {t("tutor.answer")}
          </button>
        </div>
      )}
      <button className="btn btn-primary self-start" onClick={onRedraw}>{t("tutor.redraw")}</button>
    </section>
  );
}
