import type { ComponentKind, SimResult } from "@/lib/types";

/** Same "on" limit as the checker: config/thresholds.yaml led_ion_mA. */
const ON_A = 0.001;

/** Parts whose value the simulation had to assume. Numbers built on them are not shown (ADR-0016). */
export function assumedParts(sim: SimResult | null): string[] {
  return sim?.ok ? [...new Set([...sim.placeholder_values, ...(sim.nominal_values ?? [])])].sort() : [];
}

export interface LightState { id: string; on: boolean; amps: number }

/** Lamps and LEDs with their simulated state. An LED only lights anode to cathode. */
export function lights(parts: { id: string; kind: ComponentKind }[], sim: SimResult | null): LightState[] {
  if (!sim?.ok) return [];
  return parts
    .filter((p) => p.kind === "lamp" || p.kind === "led")
    .map((p) => {
      const i = sim.branch_i[p.id] ?? 0;
      const amps = p.kind === "lamp" ? Math.abs(i) : i;
      return { id: p.id, on: amps >= ON_A, amps: Math.max(0, amps) };
    });
}
