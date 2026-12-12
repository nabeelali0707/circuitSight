"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";

import ConfirmSheet from "@/components/ConfirmSheet";
import FeedbackCard from "@/components/FeedbackCard";
import LightStatus from "@/components/LightStatus";
import Overlay from "@/components/Overlay";
import ProgressRail from "@/components/ProgressRail";
import Schematic, { editParts, type SchematicPart } from "@/components/Schematic";
import TutorPanel from "@/components/TutorPanel";
import WhatIf from "@/components/WhatIf";
import { confirm, imageUrl } from "@/lib/api";
import { assumedParts, lights } from "@/lib/glow";
import { t } from "@/lib/i18n";
import type { CounterfactualOut, PartEdit, RedrawDiff } from "@/lib/types";
import { useAnalysis } from "@/lib/useAnalysis";

function DiffBanner({ diff }: { diff: RedrawDiff }) {
  const items = [
    ...diff.resolved.map((d) => `✔ ${d.components.join(", ")} ${t("diff.fixed")}`),
    ...diff.new.map((d) => `⚠ ${t("diff.new")}: ${d.check_id} on ${d.components.join(", ")}`),
    ...diff.persisting.map((d) => `• ${d.components.join(", ")} ${t("diff.still")}`),
  ];
  if (!items.length) return null;
  return (
    <p role="status" className="rounded-xl border border-line bg-card px-4 py-3 font-medium">
      {items.join(" · ")}
    </p>
  );
}

export default function Analysis() {
  const { token, sid } = useParams<{ token: string; sid: string }>();
  const router = useRouter();
  const { state: live, reopen } = useAnalysis(sid);
  const [hover, setHover] = useState<string[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [tutorOpen, setTutorOpen] = useState(false);
  const [focusViolation, setFocusViolation] = useState<string | null>(null);
  const [whatIf, setWhatIf] = useState<{ out: CounterfactualOut; edit: PartEdit } | null>(null);
  const [pane, setPane] = useState<"sketch" | "schematic">("sketch");
  const [naturalSize, setNaturalSize] = useState<[number, number] | null>(null);

  const res = live.result;
  const imageReady = live.done.quality_gate !== undefined || !!res?.warped_uri;
  const src = imageReady && sid ? imageUrl(sid) : null; // sid is gone for a moment while leaving the page

  // size fallback when the quality_gate event carried none (older runs)
  useEffect(() => {
    if (!src || live.size) return;
    const img = new Image();
    img.onload = () => setNaturalSize([img.naturalWidth, img.naturalHeight]);
    img.src = src;
  }, [src, live.size]);

  const overlay = res?.overlay.length ? res.overlay : live.overlay;
  const nets = res?.netlist?.nets ?? live.nets;
  const violations = res?.violations.length ? res.violations : live.violations;
  const messages = useMemo(() => new Map((res?.messages ?? []).map((m) => [m.violation_id, m])), [res]);
  const parts: SchematicPart[] = useMemo(
    () =>
      res?.netlist?.components ??
      overlay.map((o) => ({ id: o.component_id, kind: o.kind, bbox: o.bbox, terminals: o.terminals ?? [] })),
    [res, overlay],
  );
  const highlight = useMemo(() => {
    const ids = new Set(hover);
    const v = violations.find((x) => x.id === focusViolation);
    v?.components.forEach((c) => ids.add(c));
    return ids;
  }, [hover, focusViolation, violations]);
  const selectedPart = res?.netlist?.components.find((c) => c.id === selected) ?? null;
  const sim = whatIf?.out.after ?? res?.sim ?? null;
  const status = res?.status ?? "running";
  const lightStates = lights(parts, sim);
  const lit = new Set(lightStates.filter((l) => l.on).map((l) => l.id));
  const questions = live.questions ?? (status === "needs_confirmation" ? res?.ambiguities ?? [] : null);

  const redraw = () => router.push(`/s/${token}?parent=${sid}`);

  return (
    <main className="mx-auto flex max-w-6xl flex-col gap-4 px-4 py-5">
      <header className="flex items-center justify-between gap-3">
        <Link href={`/s/${token}`} className="text-sm underline">← New photo</Link>
        <span className="font-mono text-xs text-muted">{sid}</span>
      </header>

      <ProgressRail live={live} timings={res?.timings_ms ?? {}} running={status === "running"} />
      {res?.redraw_diff && <DiffBanner diff={res.redraw_diff} />}

      {/* phones: swipe/tap between panes; desktop: side by side */}
      <div className="flex gap-2 md:hidden" role="tablist">
        {(["sketch", "schematic"] as const).map((p) => (
          <button key={p} role="tab" aria-selected={pane === p} className={`btn flex-1 ${pane === p ? "btn-primary" : "btn-ghost"}`} onClick={() => setPane(p)}>
            {t(`pane.${p}`)}
          </button>
        ))}
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <section className={pane === "sketch" ? "" : "hidden md:block"} aria-label={t("pane.sketch")}>
          <h2 className="mb-2 hidden font-semibold md:block">{t("pane.sketch")}</h2>
          <Overlay
            src={src}
            size={live.size ?? naturalSize}
            scanning={live.done.quality_gate === undefined && status === "running"}
            overlay={overlay}
            nets={nets}
            violations={violations}
            highlight={highlight}
            lit={lit}
            onHover={setHover}
          />
        </section>
        <section className={pane === "schematic" ? "" : "hidden md:block"} aria-label={t("pane.schematic")}>
          <h2 className="mb-2 hidden font-semibold md:block">{t("pane.schematic")}</h2>
          {parts.length ? (
            <Schematic
              parts={editParts(parts, whatIf?.edit ?? null)}
              nets={nets}
              sim={sim}
              violations={violations}
              highlight={highlight}
              lit={lit}
              selected={selected}
              onSelect={(id) => {
                setWhatIf(null);
                setSelected(id === selected ? null : id);
              }}
              onHover={setHover}
            />
          ) : (
            <div className="grid aspect-[4/3] place-items-center rounded-2xl border border-dashed border-line p-6 text-center text-muted">
              {status === "running" ? "Drawing the clean schematic…" : "No schematic: I couldn't read enough of the drawing."}
            </div>
          )}
          {whatIf && (
            <p className="mt-2 text-sm">
              Showing a <strong>what-if</strong> result.{" "}
              <button className="underline" onClick={() => { setWhatIf(null); setSelected(null); }}>Back to your circuit</button>
            </p>
          )}
        </section>
      </div>

      <LightStatus lights={lightStates} assumed={assumedParts(sim)} />

      {status === "needs_retake" && (
        <div role="alert" className="rounded-2xl border border-amber-500 bg-amber-500/10 p-4">
          <p>{t("state.needs_retake", { tip: res?.abstain_reason ?? "" })}</p>
          <Link href={`/s/${token}`} className="btn btn-primary mt-3 inline-block">{t("capture.retake")}</Link>
        </div>
      )}
      {status === "abstained" && (
        <div role="alert" className="rounded-2xl border border-amber-500 bg-amber-500/10 p-4">
          <p>{t("state.abstained")}</p>
          {res?.abstain_reason && <p className="mt-1 text-sm text-muted">{res.abstain_reason}</p>}
          <button className="btn btn-primary mt-3" onClick={redraw}>{t("tutor.redraw")}</button>
        </div>
      )}
      {(status === "error" || (live.streamError && !res)) && (
        <p role="alert" className="rounded-2xl border border-red-600 bg-red-600/10 p-4">{t("state.error")}</p>
      )}
      {status === "complete" && res?.sim && !res.sim.ok && <p className="text-muted">{t("state.sim_unavailable")}</p>}
      {status === "complete" && violations.length === 0 && (
        <p className="rounded-2xl border border-emerald-600/50 bg-emerald-600/10 p-4">{t("state.no_violations")}</p>
      )}

      {violations.length > 0 && (
        <section className="grid gap-3 md:grid-cols-2" aria-label="Feedback">
          {violations.map((v) => (
            <FeedbackCard
              key={v.id}
              violation={v}
              message={messages.get(v.id)}
              onHover={setHover}
              onTutor={(id) => {
                setFocusViolation(id);
                setTutorOpen(true);
              }}
            />
          ))}
        </section>
      )}

      {status === "complete" && (
        <div className="grid gap-4 md:grid-cols-2">
          <WhatIf sid={sid} part={selectedPart} onResult={(out, edit) => setWhatIf({ out, edit })} />
          {tutorOpen && violations.length > 0 && <TutorPanel sid={sid} onRedraw={redraw} onFocusViolation={setFocusViolation} />}
        </div>
      )}

      {questions && questions.length > 0 && (
        <ConfirmSheet
          questions={questions}
          imageSrc={src}
          overlay={overlay}
          size={live.size ?? naturalSize}
          onSubmit={async (answers) => {
            await confirm(sid, answers);
            reopen();
          }}
        />
      )}
    </main>
  );
}
