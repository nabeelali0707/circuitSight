// Okabe-Ito: colour-blind-safe categorical palette (docs/10 §2). Ground is always grey.
export const NET_COLORS = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#F0E442"];
export const GROUND = "#8a8a8a";

export const KIND_COLORS: Record<string, string> = {
  resistor: "#0072B2",
  battery: "#D55E00",
  dc_source: "#D55E00",
  led: "#CC79A7",
  diode: "#CC79A7",
  switch_open: "#009E73",
  switch_closed: "#009E73",
  lamp: "#E69F00",
  capacitor: "#56B4E9",
  ground: GROUND,
  junction: "#555555",
};

export const SEVERITY = {
  error: { color: "#c62828", icon: "✖", label: "Error" },
  warning: { color: "#b26a00", icon: "⚠", label: "Warning" },
  info: { color: "#1565c0", icon: "ℹ", label: "Note" },
} as const;

export function netColor(index: number, isGround: boolean): string {
  return isGround ? GROUND : NET_COLORS[index % NET_COLORS.length];
}

/** Engineering formatting for SI values: 0.0149 A -> "14.9 mA". */
export function si(value: number, unit: string): string {
  if (!Number.isFinite(value)) return `— ${unit}`;
  const abs = Math.abs(value);
  const steps: [number, string][] = [[1e6, "M"], [1e3, "k"], [1, ""], [1e-3, "m"], [1e-6, "µ"], [1e-9, "n"]];
  if (abs === 0) return `0 ${unit}`;
  const [scale, prefix] = steps.find(([s]) => abs >= s) ?? steps[steps.length - 1];
  const v = value / scale;
  return `${Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)} ${prefix}${unit}`;
}
