"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { createSession, deleteMyData } from "@/lib/api";
import { t } from "@/lib/i18n";

export default function Home() {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [erase, setErase] = useState<"idle" | "ask" | "done">("idle");

  // Next keeps this page alive in the background: coming back must find a working button
  useEffect(
    () => () => {
      setBusy(false);
      setErase("idle");
    },
    [],
  );

  async function eraseAll() {
    setError(null);
    try {
      await deleteMyData();
      setErase("done");
    } catch {
      setError(t("state.error"));
    }
  }

  async function start() {
    setBusy(true);
    setError(null);
    try {
      const { session_id } = await createSession();
      router.push(`/s/${session_id}`);
    } catch {
      setError(t("state.error"));
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto flex min-h-dvh max-w-xl flex-col justify-center gap-6 px-6">
      <h1 className="text-4xl font-bold tracking-tight">{t("app.name")}</h1>
      <p className="text-lg text-muted">{t("app.tagline")}</p>
      <button className="btn btn-primary self-start text-lg" onClick={start} disabled={busy}>
        {t("home.start")}
      </button>
      {error && <p role="alert" className="text-red-700 dark:text-red-400">{error}</p>}
      <p className="text-sm text-muted">{t("home.privacy")}</p>
      {erase === "idle" && (
        <button className="self-start text-sm text-muted underline" onClick={() => setErase("ask")}>{t("home.delete")}</button>
      )}
      {erase === "ask" && (
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <span>{t("home.delete.confirm")}</span>
          <button className="btn btn-ghost" onClick={eraseAll}>{t("home.delete.yes")}</button>
          <button className="btn btn-ghost" onClick={() => setErase("idle")}>{t("home.delete.no")}</button>
        </div>
      )}
      {erase === "done" && <p role="status" className="text-sm">{t("home.delete.done")}</p>}
    </main>
  );
}
