"use client";

import { chain } from "@/components/Overlay";
import { assumedParts } from "@/lib/glow";
import { KIND_COLORS, netColor, SEVERITY, si } from "@/lib/palette";
import type { BBox, ComponentKind, Net, PartEdit, SimResult, Terminal, Violation } from "@/lib/types";

export interface SchematicPart {
  id: string;
  kind: ComponentKind;
  bbox: BBox;
  terminals: Terminal[];
  value_si?: number | null;
}

interface Props {
  parts: SchematicPart[];
  nets: Net[];
  sim: SimResult | null;
  violations: Violation[];
  highlight: Set<string>;
  lit: Set<string>; // lamps and LEDs that are on
  selected: string | null;
  onSelect?: (id: string) => void;
  onHover?: (ids: string[]) => void;
}

const MAX_W = 640; // narrower for small circuits, so text stays readable on a phone
const H = 480;
const M = 70;
const GRID = 40;
const HALF = 28; // half symbol length

type Pt = [number, number];

interface Placed {
  part: SchematicPart;
  c: Pt;
  horizontal: boolean;
  ends: Record<string, Pt>; // terminal id -> schematic point
}

const UNIT: Partial<Record<ComponentKind, string>> = {
  resistor: "Ω",
  lamp: "Ω",
  battery: "V",
  dc_source: "V",
  capacitor: "F",
};

const FLIP: Record<string, string> = { pos: "neg", neg: "pos", anode: "cathode", cathode: "anode", a: "b", b: "a" };

/** The parts as they are in a what-if result (same edits as the server's sim/edits.py). */
export function editParts(parts: SchematicPart[], edit: PartEdit | null): SchematicPart[] {
  if (!edit) return parts;
  return parts.map((p) => {
    if (p.id !== edit.component) return p;
    if (edit.op === "set_value") return { ...p, value_si: edit.value };
    if (edit.op === "toggle_switch") return { ...p, kind: p.kind === "switch_open" ? "switch_closed" : "switch_open" };
    if (edit.op === "flip") return { ...p, terminals: p.terminals.map((x) => ({ ...x, role: FLIP[x.role] ?? x.role })) };
    return p;
  });
}

export function width(parts: SchematicPart[]): number {
  const n = parts.filter((p) => p.kind !== "junction").length;
  return Math.min(MAX_W, Math.max(360, 2 * M + 110 * (n - 1)));
}

/** Place parts where the student drew them, snapped to a grid (pure; exported for tests). */
export function place(parts: SchematicPart[]): Placed[] {
  const real = parts.filter((p) => p.kind !== "junction");
  if (!real.length) return [];
  const cx = real.map((p) => (p.bbox[0] + p.bbox[2]) / 2);
  const cy = real.map((p) => (p.bbox[1] + p.bbox[3]) / 2);
  const [x0, x1, y0, y1] = [Math.min(...cx), Math.max(...cx), Math.min(...cy), Math.max(...cy)];
  const sx = (width(parts) - 2 * M) / Math.max(1, x1 - x0);
  const sy = (H - 2 * M) / Math.max(1, y1 - y0);
  const s = Math.min(sx, sy);
  const taken = new Set<string>();
  return real.map((part, i) => {
    let gx = Math.round((M + (cx[i] - x0) * s) / GRID);
    const gy = Math.round((M + (cy[i] - y0) * s) / GRID);
    while (taken.has(`${gx},${gy}`)) gx += 2; // nudge collisions sideways
    taken.add(`${gx},${gy}`);
    const c: Pt = [gx * GRID, gy * GRID];
    const [bx1, by1, bx2, by2] = part.bbox;
    // where its wires leave the part says which way it lies; symbol boxes are often square
    const [t0, t1] = part.terminals;
    const horizontal = t1
      ? Math.abs(t1.xy[0] - t0.xy[0]) >= Math.abs(t1.xy[1] - t0.xy[1])
      : bx2 - bx1 >= by2 - by1;
    const ends: Record<string, Pt> = {};
    const ts = [...part.terminals].sort((a, b) =>
      horizontal ? a.xy[0] - b.xy[0] : a.xy[1] - b.xy[1],
    );
    if (ts.length === 1) ends[ts[0].id] = horizontal ? [c[0], c[1]] : [c[0], c[1] - HALF];
    ts.slice(0, 2).forEach((t, k) => {
      const d = k === 0 ? -HALF : HALF;
      ends[t.id] = horizontal ? [c[0] + d, c[1]] : [c[0], c[1] + d];
    });
    return { part, c, horizontal, ends };
  });
}

function Symbol({ kind, horizontal }: { kind: ComponentKind; horizontal: boolean }) {
  const rot = horizontal ? undefined : "rotate(90)";
  const common = { fill: "none", stroke: "currentColor", strokeWidth: 2.5, strokeLinecap: "round" as const };
  let body: React.ReactNode;
  switch (kind) {
    case "resistor":
      body = <path {...common} d="M-28,0 h8 l3,-7 l6,14 l6,-14 l6,14 l6,-14 l6,14 l3,-7 h8" />;
      break;
    case "battery":
    case "dc_source":
      body = (
        <g {...common}>
          <path d="M-28,0 h24 M4,0 h24" />
          <path d="M-4,-14 v28" strokeWidth={3} />
          <path d="M4,-8 v16" strokeWidth={5} />
          <text x={-14} y={-16} fontSize={11} fill="currentColor" stroke="none">+</text>
        </g>
      );
      break;
    case "led":
    case "diode":
      body = (
        <g {...common}>
          <path d="M-28,0 h18 M10,0 h18" />
          <path d="M-10,-10 L10,0 L-10,10 Z" />
          <path d="M10,-10 v20" />
          {kind === "led" && <path d="M0,-14 l6,-8 M6,-12 l6,-8" strokeWidth={1.8} />}
        </g>
      );
      break;
    case "lamp":
      body = (
        <g {...common}>
          <path d="M-28,0 h16 M12,0 h16" />
          <circle r={12} />
          <path d="M-8,-8 L8,8 M8,-8 L-8,8" strokeWidth={1.8} />
        </g>
      );
      break;
    case "capacitor":
      body = <path {...common} d="M-28,0 h24 M4,0 h24 M-4,-12 v24 M4,-12 v24" />;
      break;
    case "switch_open":
      body = <path {...common} d="M-28,0 h16 M-12,0 l22,-12 M12,0 h16" />;
      break;
    case "switch_closed":
      body = <path {...common} d="M-28,0 h56" />;
      break;
    case "ground":
      body = <path {...common} d="M0,-28 v20 M-14,-8 h28 M-9,-2 h18 M-4,4 h8" />;
      break;
    default:
      body = <rect {...common} x={-14} y={-10} width={28} height={20} />;
  }
  return <g transform={kind === "ground" ? undefined : rot}>{body}</g>;
}

const ROLE_ORDER: Record<string, number> = { a: 0, anode: 0, pos: 0, b: 1, cathode: 1, neg: 1 };

/**
 * Arrow beside a part in the direction conventional current flows (SimResult sign convention:
 * + = a->b / anode->cathode through the part; for sources + = out of pos, i.e. neg->pos inside).
 */
export function flowDirection(kind: ComponentKind, i: number): "first_to_second" | "second_to_first" {
  const source = kind === "battery" || kind === "dc_source";
  return (i > 0) !== source ? "first_to_second" : "second_to_first";
}

function CurrentArrow({ part, ends, horizontal, sim, maxI, sized }: {
  part: SchematicPart; ends: Record<string, Pt>; horizontal: boolean; sim: SimResult | null; maxI: number; sized: boolean;
}) {
  const i = sim?.ok ? sim.branch_i[part.id] : undefined;
  if (i === undefined || Math.abs(i) < 1e-6 || part.kind === "ground") return null;
  const ts = [...part.terminals].sort((a, b) => (ROLE_ORDER[a.role] ?? 9) - (ROLE_ORDER[b.role] ?? 9));
  if (ts.length < 2 || !ends[ts[0].id] || !ends[ts[1].id]) return null;
  const [p, q] = flowDirection(part.kind, i) === "first_to_second" ? [ends[ts[0].id], ends[ts[1].id]] : [ends[ts[1].id], ends[ts[0].id]];
  const dx = Math.sign(q[0] - p[0]);
  const dy = Math.sign(q[1] - p[1]);
  const off: Pt = horizontal ? [0, -20] : [-20, 0];
  const ax = off[0] - dx * 12;
  const ay = off[1] - dy * 12;
  const bx = off[0] + dx * 10;
  const by = off[1] + dy * 10;
  const width = sized ? 1.5 + 4.5 * (Math.abs(i) / maxI) : 3;
  return (
    <g>
      <line x1={ax} y1={ay} x2={bx} y2={by} stroke="var(--accent)" strokeWidth={width} />
      <path
        d={`M${bx + dx * 7},${by + dy * 7} L${bx - dy * 5},${by + dx * 5} L${bx + dy * 5},${by - dx * 5} Z`}
        fill="var(--accent)"
      />
      <title>{sized ? `I(${part.id}) = ${si(Math.abs(i), "A")}` : `Current flows through ${part.id}`}</title>
    </g>
  );
}

/** Manhattan path through ordered points. */
function manhattan(pts: Pt[]): string {
  return pts.map((p, i) => (i === 0 ? `M${p[0]},${p[1]}` : `H${p[0]} V${p[1]}`)).join(" ");
}

export default function Schematic({ parts, nets, sim, violations, highlight, lit: on, selected, onSelect, onHover }: Props) {
  const placed = place(parts);
  const height = Math.min(H, Math.max(0, ...placed.map((p) => p.c[1])) + M); // no empty space below a flat circuit
  const pos = new Map<string, Pt>();
  placed.forEach((p) => Object.entries(p.ends).forEach(([id, pt]) => pos.set(id, pt)));
  const bad = new Map<string, Violation["severity"]>();
  violations.forEach((v) => v.components.forEach((c) => !bad.has(c) && bad.set(c, v.severity)));
  const assumed = assumedParts(sim); // then only directions are known, not sizes
  const maxI = Math.max(1e-9, ...Object.values(sim?.branch_i ?? {}).map(Math.abs));

  return (
    <figure className="w-full overflow-hidden rounded-2xl border border-line bg-card text-foreground">
      <svg viewBox={`0 0 ${width(parts) + M} ${height}`} className="mx-auto block h-auto max-h-[70dvh] w-full" role="group" aria-label="Clean schematic with node voltages">
        <defs>
          <radialGradient id="glow-schematic">
            <stop offset="0" stopColor="#FFD23F" stopOpacity="0.95" />
            <stop offset="0.45" stopColor="#FFD23F" stopOpacity="0.5" />
            <stop offset="1" stopColor="#FFD23F" stopOpacity="0" />
          </radialGradient>
        </defs>
        {nets.map((n, i) => {
          const pts = chain(n.terminals.map((t) => pos.get(t)).filter((p): p is Pt => !!p));
          if (!pts.length) return null;
          const color = netColor(i, n.is_ground);
          const v = sim?.ok ? sim.node_v[n.id] : undefined;
          const label = n.is_ground ? `${n.id} · 0 V` : v !== undefined && !assumed.length ? `${n.id} · ${si(v, "V")}` : n.id;
          const [lx, ly] = pts[0];
          return (
            <g key={n.id}>
              <path d={manhattan(pts)} fill="none" stroke={color} strokeWidth={3} strokeLinejoin="round" />
              {pts.map((p, k) => (
                <circle key={k} cx={p[0]} cy={p[1]} r={pts.length > 2 ? 3.5 : 2} fill={color} />
              ))}
              <g transform={`translate(${lx + 6},${ly - 10})`}>
                <rect x={-3} y={-12} width={label.length * 7 + 6} height={16} rx={4} fill="var(--card)" stroke={color} />
                <text fontSize={11} fontFamily="var(--font-mono)" fill="currentColor">{label}</text>
              </g>
            </g>
          );
        })}

        {placed.map(({ part, c, horizontal, ends }) => {
          const sev = bad.get(part.id);
          const lit = highlight.has(part.id) || selected === part.id;
          const unit = UNIT[part.kind];
          return (
            <g
              key={part.id}
              transform={`translate(${c[0]},${c[1]})`}
              className="cursor-pointer"
              style={{ color: `color-mix(in oklab, ${sev ? SEVERITY[sev].color : KIND_COLORS[part.kind]} var(--ink), white)` }}
              onClick={() => onSelect?.(part.id)}
              onMouseEnter={() => onHover?.([part.id])}
              onMouseLeave={() => onHover?.([])}
              role="button"
              aria-label={`${part.id} ${part.kind}`}
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key !== "Enter" && e.key !== " ") return;
                e.preventDefault(); // Space would scroll the page
                onSelect?.(part.id);
              }}
            >
              {lit && <rect x={-36} y={-36} width={72} height={72} rx={10} fill="currentColor" fillOpacity={0.1} />}
              {sev && <rect x={-34} y={-34} width={68} height={68} rx={10} fill="none" stroke="currentColor" strokeWidth={2} className="anim-pulse" />}
              {on.has(part.id) && <circle r={46} fill="url(#glow-schematic)" className="anim-glow" />}
              <Symbol kind={part.kind} horizontal={horizontal} />
              <text
                x={horizontal ? 0 : 20}
                y={horizontal ? 26 : 4}
                fontSize={12}
                textAnchor={horizontal ? "middle" : "start"}
                fill="currentColor"
                fontWeight={600}
              >
                {sev ? `${SEVERITY[sev].icon} ` : ""}
                {part.id}
                {unit && part.value_si != null ? ` ${si(part.value_si, unit)}` : ""}
              </text>
              <CurrentArrow part={part} ends={ends} horizontal={horizontal} sim={sim} maxI={maxI} sized={!assumed.length} />
            </g>
          );
        })}
      </svg>
      {sim?.ok && (
        <figcaption className="border-t border-line px-3 py-2 font-mono text-xs text-muted">
          {Object.entries(sim.branch_i)
            .filter(([, v]) => Math.abs(v) > 1e-9)
            .map(([k, v]) => (assumed.length ? k : `I(${k}) = ${si(v, "A")}`))
            .join(" · ")
            .replace(/^(?=.)/, assumed.length ? "Current flows through: " : "") || "No current flows."}
        </figcaption>
      )}
    </figure>
  );
}
