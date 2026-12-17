"use client";

import { useEffect, useRef, useState } from "react";

import { counterfactual } from "@/lib/api";
import { assumedParts } from "@/lib/glow";
import { t } from "@/lib/i18n";
import { si } from "@/lib/palette";
import type { Component, CounterfactualOut, EditOp, PartEdit } from "@/lib/types";

interface Props {
  sid: string;
  part: Component | null;
  onResult: (out: CounterfactualOut, edit: PartEdit) => void;
}

const POLAR = new Set(["led", "diode", "battery", "dc_source"]);

/** Slider position (0..1000) <-> value. Resistors use a log scale 10 Ω..1 MΩ. */
export function sliderToValue(kind: string, pos: number): number {
  if (kind === "battery" || kind === "dc_source") return Math.round((0.5 + (pos / 1000) * 23.5) * 10) / 10;
  const v = 10 ** (1 + (pos / 1000) * 5);
  const mag = 10 ** Math.floor(Math.log10(v));
  return Math.round((v / mag) * 10) / 10 * mag;
}

export function valueToSlider(kind: string, value: number): number {
  if (kind === "battery" || kind === "dc_source") return Math.round(((value - 0.5) / 23.5) * 1000);
  return Math.round(((Math.log10(Math.max(10, Math.min(1e6, value))) - 1) / 5) * 1000);
}

/** An unread value stays "?" until the student picks one: the slider position is not a reading. */
export function sliderLabel(id: string, kind: string, value: number, chosen: boolean): string {
  const unit = kind === "battery" || kind === "dc_source" ? "V" : "Ω";
  return chosen ? `${id} = ${si(value, unit)}` : `${id} = ? ${t("whatif.pick")}`;
}

export default function WhatIf({ sid, part, onResult }: Props) {
  if (!part) return <p className="text-sm text-muted">{t("whatif.hint")}</p>;
  // keyed by part: switching parts starts from that part's own value
  return <PartWhatIf key={part.id} sid={sid} part={part} onResult={onResult} />;
}

function PartWhatIf({ sid, part, onResult }: Props & { part: Component }) {
  const [pos, setPos] = useState(() => (part.value_si != null ? valueToSlider(part.kind, part.value_si) : 500));
  const [chosen, setChosen] = useState(part.value_si != null);
  const [out, setOut] = useState<CounterfactualOut | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => () => window.clearTimeout(timer.current), []);

  async function run(op: EditOp, value?: number) {
    try {
      const res = await counterfactual(sid, op, part.id, value);
      setOut(res);
      onResult(res, { component: part.id, op, value });
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : t("state.error"));
    }
  }

  const valued = ["resistor", "lamp", "battery", "dc_source"].includes(part.kind);
  const value = sliderToValue(part.kind, pos);
  const assumed = out ? [...new Set([...assumedParts(out.before), ...assumedParts(out.after)])] : [];

  return (
    <section className="flex flex-col gap-3 rounded-2xl border border-line bg-card p-4">
      <h2 className="font-bold">{t("whatif.title")} {part.id}</h2>
      {valued && (
        <label className="flex flex-col gap-1">
          <span className="font-mono text-sm">{sliderLabel(part.id, part.kind, value, chosen)}</span>
          <input
            type="range"
            min={0}
            max={1000}
            value={pos}
            onChange={(e) => {
              setPos(Number(e.target.value));
              setChosen(true);
            }}
            onPointerUp={() => {
              if (!chosen) return;
              window.clearTimeout(timer.current);
              timer.current = window.setTimeout(() => void run("set_value", value), 150);
            }}
            onKeyUp={() => {
              if (!chosen) return;
              window.clearTimeout(timer.current);
              timer.current = window.setTimeout(() => void run("set_value", value), 150);
            }}
            className="min-h-11"
          />
        </label>
      )}
      <div className="flex flex-wrap gap-2">
        {POLAR.has(part.kind) && <button className="btn btn-ghost" onClick={() => void run("flip")}>{t("whatif.flip")}</button>}
        {part.kind.startsWith("switch") && (
          <button className="btn btn-ghost" onClick={() => void run("toggle_switch")}>{t("whatif.toggle")}</button>
        )}
      </div>
      {error && <p role="alert" className="text-sm text-red-700 dark:text-red-400">{error}</p>}
      {out && assumed.length > 0 && <p className="text-sm text-muted">{t("light.assumed", { ids: assumed.join(", ") })}</p>}
      {out && !assumed.length && (
        <ul className="font-mono text-xs">
          {Object.entries(out.delta.branch_i ?? {})
            .filter(([, d]) => Math.abs(d) > 1e-9)
            .map(([k, d]) => (
              <li key={k}>
                I({k}): {si(out.before.branch_i[k] ?? 0, "A")} → {si(out.after.branch_i[k] ?? 0, "A")}
                {"  "}({d > 0 ? "+" : ""}{si(d, "A")})
              </li>
            ))}
          {Object.entries(out.delta.node_v ?? {})
            .filter(([, d]) => Math.abs(d) > 1e-9)
            .map(([k]) => (
              <li key={k}>
                V({k}): {si(out.before.node_v[k] ?? 0, "V")} → {si(out.after.node_v[k] ?? 0, "V")}
              </li>
            ))}
        </ul>
      )}
    </section>
  );
}
