"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { createSession } from "@/lib/api";
import { t } from "@/lib/i18n";

export default function Home() {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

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
      {error && <p role="alert" className="text-red-700">{error}</p>}
      <p className="text-sm text-muted">{t("home.privacy")}</p>
    </main>
  );
}
