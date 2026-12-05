"use client";

import { useCallback, useEffect, useReducer, useRef } from "react";

import { eventsUrl, getResult } from "./api";
import type { AnalysisResult, Ambiguity, Net, OverlayItem, PipelineEvent, Violation } from "./types";

export const STAGES = [
  "quality_gate",
  "perceive",
  "netlist",
  "validate_netlist",
  "simulate",
  "checks_final",
  "verbalize",
] as const;
export type Stage = (typeof STAGES)[number];

export interface LiveState {
  done: Partial<Record<Stage, number>>; // stage -> ms since the stream opened
  failed: Partial<Record<Stage, boolean>>;
  size: [number, number] | null; // warped image size
  overlay: OverlayItem[];
  nets: Net[];
  violations: Violation[];
  questions: Ambiguity[] | null;
  result: AnalysisResult | null;
  streamError: boolean;
}

const initial: LiveState = {
  done: {},
  failed: {},
  size: null,
  overlay: [],
  nets: [],
  violations: [],
  questions: null,
  result: null,
  streamError: false,
};

type Action =
  | { type: "reset" }
  | { type: "event"; ev: PipelineEvent; at: number }
  | { type: "questions"; questions: Ambiguity[] }
  | { type: "result"; result: AnalysisResult }
  | { type: "streamError" };

/** Pure reducer over SSE events (unit-testable). Events are replayed from the start on reconnect. */
export function reduce(state: LiveState, action: Action): LiveState {
  switch (action.type) {
    case "reset":
      return initial;
    case "questions":
      return { ...state, questions: action.questions };
    case "result":
      return { ...state, result: action.result, questions: action.result.status === "needs_confirmation" ? state.questions : null };
    case "streamError":
      return { ...state, streamError: true };
    case "event": {
      const { ev, at } = action;
      if (ev.event !== "node_finished") return state;
      const node = ev.node as Stage;
      const p = ev.payload ?? {};
      const next: LiveState = { ...state };
      if ((STAGES as readonly string[]).includes(node) && next.done[node] === undefined) {
        next.done = { ...next.done, [node]: at };
      }
      if (p.ok === false) next.failed = { ...next.failed, [node]: true };
      if (node === "quality_gate" && Array.isArray(p.size)) next.size = p.size as [number, number];
      if (node === "perceive" && Array.isArray(p.components)) next.overlay = p.components as OverlayItem[];
      if (node === "netlist" && Array.isArray(p.nets)) next.nets = p.nets as Net[];
      if (node === "checks_final" && Array.isArray(p.violations)) next.violations = p.violations as Violation[];
      return next;
    }
  }
}

/**
 * Follow one submission: stream pipeline events for the animation, then load the full result
 * (GET /submissions/{sid} is the source of truth once the stream ends).
 */
export function useAnalysis(sid: string) {
  const [state, dispatch] = useReducer(reduce, initial);
  const sourceRef = useRef<EventSource | null>(null);

  const load = useCallback(async () => {
    try {
      dispatch({ type: "result", result: await getResult(sid) });
    } catch {
      dispatch({ type: "streamError" });
    }
  }, [sid]);

  const open = useCallback(() => {
    sourceRef.current?.close();
    dispatch({ type: "reset" });
    const t0 = performance.now();
    const es = new EventSource(eventsUrl(sid));
    sourceRef.current = es;
    const finish = () => {
      es.close();
      void load();
    };
    es.addEventListener("node_finished", (e) => {
      dispatch({ type: "event", ev: JSON.parse((e as MessageEvent).data), at: Math.round(performance.now() - t0) });
    });
    es.addEventListener("analysis_complete", finish);
    es.addEventListener("confirmation_required", (e) => {
      const data = JSON.parse((e as MessageEvent).data) as { questions?: Ambiguity[] };
      dispatch({ type: "questions", questions: data.questions ?? [] });
      finish();
    });
    // the server closes the stream when the run ends (e.g. needs_retake): don't auto-reconnect
    es.onerror = finish;
  }, [sid, load]);

  useEffect(() => {
    open();
    return () => sourceRef.current?.close();
  }, [open]);

  return { state, reopen: open, reload: load };
}
