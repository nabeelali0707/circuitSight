"use client";

import { KIND_COLORS, netColor, SEVERITY } from "@/lib/palette";
import type { Net, OverlayItem, Violation } from "@/lib/types";

interface Props {
  src: string | null;
  size: [number, number] | null;
  scanning: boolean;
  overlay: OverlayItem[];
  nets: Net[];
  violations: Violation[];
  highlight: Set<string>;
  lit: Set<string>; // lamps and LEDs that are on
  onHover?: (ids: string[]) => void;
}

const POLAR = new Set(["led", "diode", "battery", "dc_source"]);

/** Order terminal points along a net so the drawn path is short (greedy nearest neighbour). */
export function chain(points: [number, number][]): [number, number][] {
  if (points.length < 3) return points;
  const rest = [...points];
  const out = [rest.shift()!];
  while (rest.length) {
    const [x, y] = out[out.length - 1];
    let best = 0;
    let bd = Infinity;
    rest.forEach(([px, py], i) => {
      const d = (px - x) ** 2 + (py - y) ** 2;
      if (d < bd) {
        bd = d;
        best = i;
      }
    });
    out.push(rest.splice(best, 1)[0]);
  }
  return out;
}

export default function Overlay({ src, size, scanning, overlay, nets, violations, highlight, lit: on, onHover }: Props) {
  const [w, h] = size ?? [1000, 750];
  const stroke = Math.max(2, w / 300);
  const font = Math.max(12, w / 55);
  const termXY = new Map<string, [number, number]>();
  overlay.forEach((c) => c.terminals?.forEach((t) => termXY.set(t.id, t.xy)));
  const severityOf = new Map<string, Violation["severity"]>();
  for (const v of violations) {
    for (const c of v.components) {
      const prev = severityOf.get(c);
      if (!prev || v.severity === "error" || (v.severity === "warning" && prev === "info")) severityOf.set(c, v.severity);
    }
  }

  return (
    <figure className="relative w-full overflow-hidden rounded-2xl border border-line bg-white">
      <svg viewBox={`0 0 ${w} ${h}`} className="block h-auto w-full" role="img" aria-label="Your sketch with the parts and wires I found">
        {src && <image href={src} x={0} y={0} width={w} height={h} preserveAspectRatio="xMidYMid meet" />}

        {/* 4. wires, net by net */}
        {nets.map((n, i) => {
          const pts = chain(n.terminals.map((t) => termXY.get(t)).filter((p): p is [number, number] => !!p));
          if (pts.length < 2) return null;
          return (
            <polyline
              key={n.id}
              points={pts.map((p) => p.join(",")).join(" ")}
              pathLength={1}
              fill="none"
              stroke={netColor(i, n.is_ground)}
              strokeWidth={stroke * 1.6}
              strokeOpacity={0.75}
              strokeLinecap="round"
              strokeLinejoin="round"
              className="anim-draw"
              style={{ animationDelay: `${i * 80}ms` }}
            >
              <title>{n.is_ground ? `${n.id} (ground)` : n.id}</title>
            </polyline>
          );
        })}

        {/* 2. boxes, 3. polarity, 5. violations */}
        {overlay.map((c, i) => {
          const [x1, y1, x2, y2] = c.bbox;
          const color = KIND_COLORS[c.kind] ?? "#555";
          const sev = severityOf.get(c.component_id);
          const lit = highlight.has(c.component_id);
          const term = Object.fromEntries((c.terminals ?? []).map((t) => [t.role, t.xy]));
          const from = term.anode ?? term.pos;
          const to = term.cathode ?? term.neg;
          return (
            <g
              key={c.component_id}
              className="anim-pop"
              style={{ animationDelay: `${i * 40}ms` }}
              onMouseEnter={() => onHover?.([c.component_id])}
              onMouseLeave={() => onHover?.([])}
            >
              {on.has(c.component_id) && (
                <circle
                  cx={(x1 + x2) / 2}
                  cy={(y1 + y2) / 2}
                  r={Math.max(x2 - x1, y2 - y1) * 1.1}
                  fill="url(#glow-sketch)"
                  className="anim-glow"
                />
              )}
              <rect
                x={x1}
                y={y1}
                width={x2 - x1}
                height={y2 - y1}
                rx={stroke * 2}
                fill={color}
                fillOpacity={lit ? 0.22 : 0.08}
                stroke={color}
                strokeWidth={lit ? stroke * 2 : stroke}
              />
              {sev && (
                <rect
                  x={x1 - stroke * 3}
                  y={y1 - stroke * 3}
                  width={x2 - x1 + stroke * 6}
                  height={y2 - y1 + stroke * 6}
                  rx={stroke * 3}
                  fill="none"
                  stroke={SEVERITY[sev].color}
                  strokeWidth={stroke * 1.5}
                  className="anim-pulse"
                />
              )}
              <g transform={`translate(${x1},${Math.max(font, y1 - 4)})`}>
                <rect y={-font} width={font * (c.component_id.length * 0.62 + 3.2)} height={font * 1.25} rx={4} fill={color} />
                <text x={font * 0.3} y={-font * 0.12} fontSize={font} fill="white" fontWeight={600}>
                  {sev ? `${SEVERITY[sev].icon} ` : ""}
                  {c.component_id} {Math.round(c.conf * 100)}%
                </text>
              </g>
              {POLAR.has(c.kind) && from && to && (
                <line
                  x1={from[0]}
                  y1={from[1]}
                  x2={to[0]}
                  y2={to[1]}
                  stroke={c.polarity === "unknown" ? "#b26a00" : "#111"}
                  strokeWidth={stroke}
                  strokeDasharray={c.polarity === "unknown" ? `${stroke * 2} ${stroke * 2}` : undefined}
                  markerEnd="url(#arrow)"
                />
              )}
            </g>
          );
        })}

        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="#111" />
          </marker>
          <radialGradient id="glow-sketch">
            <stop offset="0" stopColor="#FFD23F" stopOpacity="0.95" />
            <stop offset="0.45" stopColor="#FFD23F" stopOpacity="0.5" />
            <stop offset="1" stopColor="#FFD23F" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="scan" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#56B4E9" stopOpacity="0" />
            <stop offset="0.5" stopColor="#56B4E9" stopOpacity="0.35" />
            <stop offset="1" stopColor="#56B4E9" stopOpacity="0" />
          </linearGradient>
        </defs>
        {/* 1. scanning shimmer while the photo is checked */}
        {scanning && <rect className="anim-shimmer" x={0} y={0} width={w} height={h} fill="url(#scan)" />}
      </svg>

      {/* text equivalent for screen readers (docs/10 §3) */}
      <figcaption className="sr-only">
        <p>Parts I found:</p>
        <ul>
          {overlay.map((c) => (
            <li key={c.component_id}>
              {c.component_id}: {c.kind}, {Math.round(c.conf * 100)}% sure{on.has(c.component_id) ? ", on" : ""}
              {severityOf.get(c.component_id)
                ? `, flagged: ${SEVERITY[severityOf.get(c.component_id)!].label.toLowerCase()}`
                : ""}
            </li>
          ))}
        </ul>
        <p>Connections:</p>
        <ul>
          {nets.map((n) => (
            <li key={n.id}>
              {n.id}
              {n.is_ground ? " (ground)" : ""}: {n.terminals.join(", ")}
            </li>
          ))}
        </ul>
      </figcaption>
    </figure>
  );
}
