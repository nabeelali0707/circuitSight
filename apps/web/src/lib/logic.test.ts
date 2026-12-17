import { describe, expect, it } from "vitest";

import { chain } from "@/components/Overlay";
import { editParts, flowDirection, place, type SchematicPart } from "@/components/Schematic";
import { sliderLabel, sliderToValue, valueToSlider } from "@/components/WhatIf";
import { optionLabel, polarityMark, visibleQuestions } from "@/components/ConfirmSheet";
import { netColor, GROUND, si } from "@/lib/palette";
import { assess } from "@/lib/quality";
import { assumedParts, lights } from "@/lib/glow";
import type { Ambiguity, OverlayItem, SimResult } from "@/lib/types";
import { reduce, type LiveState } from "@/lib/useAnalysis";
import { t } from "@/lib/i18n";

const empty = reduce({} as LiveState, { type: "reset" });

describe("SSE reducer", () => {
  it("records stages, overlay, nets and violations from node_finished events", () => {
    let s = reduce(empty, {
      type: "event",
      at: 120,
      ev: { event: "node_finished", node: "quality_gate", payload: { ok: true, size: [1200, 900] } },
    });
    s = reduce(s, {
      type: "event",
      at: 300,
      ev: { event: "node_finished", node: "perceive", payload: { components: [{ component_id: "R1" }] } },
    });
    s = reduce(s, {
      type: "event",
      at: 400,
      ev: { event: "node_finished", node: "netlist", payload: { ok: false } },
    });
    expect(s.done).toEqual({ quality_gate: 120, perceive: 300, netlist: 400 });
    expect(s.size).toEqual([1200, 900]);
    expect(s.overlay).toHaveLength(1);
    expect(s.failed.netlist).toBe(true);
  });

  it("keeps the first timing when events are replayed and ignores unknown nodes", () => {
    const ev = { event: "node_finished" as const, node: "simulate", payload: {} };
    let s = reduce(empty, { type: "event", at: 10, ev });
    s = reduce(s, { type: "event", at: 99, ev });
    s = reduce(s, { type: "event", at: 5, ev: { ...ev, node: "ingest" } });
    expect(s.done).toEqual({ simulate: 10 });
  });

  it("clears questions once a result says the run moved on", () => {
    let s = reduce(empty, { type: "questions", questions: [] });
    expect(s.questions).toEqual([]);
    s = reduce(s, { type: "result", result: { status: "complete" } as never });
    expect(s.questions).toBeNull();
  });
});

describe("drawing helpers", () => {
  it("chains net points by nearest neighbour", () => {
    expect(chain([[0, 0], [10, 0], [1, 0]])).toEqual([[0, 0], [1, 0], [10, 0]]);
  });

  it("places parts on a grid, keeps relative positions and orders ends by drawing position", () => {
    const placed = place([
      { id: "V1", kind: "battery", bbox: [0, 40, 20, 80], terminals: [
        { id: "V1.pos", role: "pos", xy: [10, 40] }, { id: "V1.neg", role: "neg", xy: [10, 80] }] },
      { id: "R1", kind: "resistor", bbox: [100, 0, 160, 20], terminals: [
        { id: "R1.b", role: "b", xy: [160, 10] }, { id: "R1.a", role: "a", xy: [100, 10] }] },
      { id: "J1", kind: "junction", bbox: [0, 0, 1, 1], terminals: [] },
    ]);
    expect(placed.map((p) => p.part.id)).toEqual(["V1", "R1"]);
    const [v1, r1] = placed;
    expect(v1.c[0]).toBeLessThan(r1.c[0]);
    expect(v1.c[1]).toBeGreaterThan(r1.c[1]);
    expect(v1.horizontal).toBe(false);
    expect(r1.ends["R1.a"][0]).toBeLessThan(r1.ends["R1.b"][0]); // a drawn on the left stays left
    for (const p of placed) expect(p.c.every((v) => v % 40 === 0)).toBe(true);
  });

  it("turns a part the way its terminals lie, even when its box is wider than tall", () => {
    const [lamp] = place([
      { id: "LMP1", kind: "lamp", bbox: [0, 0, 100, 90], terminals: [
        { id: "LMP1.a", role: "a", xy: [50, 0] }, { id: "LMP1.b", role: "b", xy: [50, 90] }] },
    ]);
    expect(lamp.horizontal).toBe(false);
  });

  it("follows the SimResult current sign convention", () => {
    expect(flowDirection("resistor", 0.01)).toBe("first_to_second");
    expect(flowDirection("led", -0.01)).toBe("second_to_first");
    // sources: + = delivered out of pos, i.e. neg -> pos inside the source
    expect(flowDirection("battery", 0.01)).toBe("second_to_first");
  });
});

describe("formatting and inputs", () => {
  it("formats SI values", () => {
    expect(si(0.0147, "A")).toBe("14.7 mA");
    expect(si(4700, "Ω")).toBe("4.70 kΩ");
    expect(si(0, "V")).toBe("0 V");
    expect(si(9, "V")).toBe("9.00 V");
  });

  it("uses grey for ground and the palette otherwise", () => {
    expect(netColor(3, true)).toBe(GROUND);
    expect(netColor(0, false)).not.toBe(GROUND);
  });

  it("maps resistor sliders on a log scale and round-trips", () => {
    expect(sliderToValue("resistor", 0)).toBe(10);
    expect(sliderToValue("resistor", 1000)).toBe(1e6);
    expect(sliderToValue("resistor", valueToSlider("resistor", 4700))).toBeCloseTo(4700, -2);
    expect(sliderToValue("battery", 1000)).toBe(24);
  });

  it("labels server option codes for students", () => {
    expect(optionLabel("as_detected")).toBe("Yes, as marked");
    expect(optionLabel("some_new_code")).toBe("some new code");
  });

  it("fills message templates", () => {
    expect(t("state.needs_retake", { tip: "Too dark." })).toContain("Too dark.");
  });
});

describe("lamps and assumed values", () => {
  const sim = (branch_i: Record<string, number>, over: Partial<SimResult> = {}): SimResult => ({
    ok: true, engine: "mna", node_v: {}, branch_i, error: null, placeholder_values: [], ...over,
  });

  it("lights a lamp in either direction but an LED only forwards", () => {
    const parts = [{ id: "LMP1", kind: "lamp" as const }, { id: "D1", kind: "led" as const }, { id: "R1", kind: "resistor" as const }];
    const out = lights(parts, sim({ LMP1: -0.09, D1: -0.01, R1: 0.09 }));
    expect(out.map((l) => [l.id, l.on])).toEqual([["LMP1", true], ["D1", false]]);
    expect(lights(parts, sim({}, { ok: false }))).toEqual([]);
  });

  it("lists every assumed part once", () => {
    expect(assumedParts(sim({}, { placeholder_values: ["V1"], nominal_values: ["LMP1"] }))).toEqual(["LMP1", "V1"]);
    expect(assumedParts(null)).toEqual([]);
  });

  it("marks the + end of a source and the bar of a diode", () => {
    const part = (kind: string, a: string, b: string) =>
      ({ component_id: "X1", kind, terminals: [{ id: "1", role: a, xy: [1, 1] }, { id: "2", role: b, xy: [2, 2] }] }) as unknown as OverlayItem;
    const q = { kind: "polarity", component: "X1" } as Ambiguity;
    expect(polarityMark(q, [part("battery", "pos", "neg")])).toEqual({ xy: [1, 1], label: "+" });
    expect(polarityMark(q, [part("led", "anode", "cathode")])).toEqual({ xy: [2, 2], label: "bar" });
    expect(polarityMark({ ...q, kind: "component_class" }, [part("led", "anode", "cathode")])).toBeNull();
  });

  it("shows a what-if edit on the schematic", () => {
    const led: SchematicPart = { id: "D1", kind: "led", bbox: [0, 0, 9, 9], terminals: [{ id: "x", role: "anode", xy: [0, 0] }, { id: "y", role: "cathode", xy: [9, 0] }] };
    const r: SchematicPart = { id: "R1", kind: "resistor", bbox: [0, 0, 9, 9], terminals: [], value_si: 100 };
    expect(editParts([led, r], { component: "D1", op: "flip" })[0].terminals.map((x) => x.role)).toEqual(["cathode", "anode"]);
    expect(editParts([led, r], { component: "R1", op: "set_value", value: 2000 })[1].value_si).toBe(2000);
    expect(editParts([led, r], null)).toEqual([led, r]);
  });

  it("shows three questions plus all value fields", () => {
    const q = (id: string, kind: Ambiguity["kind"]) => ({ id, kind }) as Ambiguity;
    const qs = [q("v1", "value_unreadable"), ...["a", "b", "c", "d"].map((i) => q(i, "polarity")), q("v2", "value_unreadable")];
    expect(visibleQuestions(qs).map((x) => x.id)).toEqual(["a", "b", "c", "v1", "v2"]);
  });
});

describe("client photo check", () => {
  const W = 64;
  const H = 48;
  const page = (paper: number, ink: number | null) => {
    const g = new Float32Array(W * H).fill(paper);
    if (ink !== null) for (let x = 8; x < 56; x++) for (const y of [10, 11, 36, 37]) g[y * W + x] = ink;
    return g;
  };

  it("accepts bright paper with dark ink", () => {
    expect(assess(page(245, 20), W, H).key).toBe("capture.tip.ok");
  });
  it("flags dark, washed-out and blurry photos", () => {
    expect(assess(page(30, 0), W, H).key).toBe("capture.tip.dark");
    expect(assess(page(250, null), W, H).key).toBe("capture.tip.bright");
    expect(assess(page(150, 140), W, H).key).toBe("capture.tip.blur");
  });
});

describe("what-if slider label", () => {
  it("shows no number for an unread value until the student picks one", () => {
    expect(sliderLabel("LMP1", "lamp", 3200, false)).not.toMatch(/\d\s*k|Ω/);
    expect(sliderLabel("LMP1", "lamp", 3200, true)).toContain("Ω");
    expect(sliderLabel("V1", "battery", 9, true)).toContain("V");
  });
});
