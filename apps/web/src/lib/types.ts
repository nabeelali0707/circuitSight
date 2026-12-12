// Mirrors apps/api/app/schemas.py and the /v1 routes (docs/09). Keep in sync by hand.

export type BBox = [number, number, number, number]; // x1, y1, x2, y2 in warped-page pixels

export type ComponentKind =
  | "resistor" | "dc_source" | "battery" | "led" | "diode" | "switch_open"
  | "switch_closed" | "lamp" | "capacitor" | "ground" | "junction";

export interface Terminal { id: string; xy: [number, number]; role: string }

export interface Component {
  id: string;
  kind: ComponentKind;
  bbox: BBox;
  det_conf: number;
  axis: "horizontal" | "vertical" | null;
  polarity: "a_to_b" | "b_to_a" | "n/a" | "unknown";
  polarity_conf: number;
  polarized: boolean;
  value_text: string | null;
  value_si: number | null;
  value_nominal: boolean;
  terminals: Terminal[];
}

export interface Net { id: string; terminals: string[]; is_ground: boolean }
export interface Netlist { components: Component[]; nets: Net[]; ground_net: string | null }

export interface Ambiguity {
  id: string;
  kind: "junction_vs_crossover" | "polarity" | "dangling_wire" | "component_class" | "value_unreadable";
  region: BBox;
  question: string;
  options: string[];
  impact: number;
  component: string | null;
}

export interface Violation {
  id: string;
  check_id: string;
  severity: "error" | "warning" | "info";
  skill: string;
  components: string[];
  nets: string[];
  evidence: Record<string, unknown>;
  source: "structural" | "simulation" | "claim";
}

export interface FeedbackMessage {
  violation_id: string;
  title: string;
  explanation: string;
  concept: string;
  numbers_used: string[];
  source: "llm" | "template";
}

export interface SimResult {
  ok: boolean;
  engine: "ngspice" | "mna" | "none";
  node_v: Record<string, number>;
  branch_i: Record<string, number>;
  error: string | null;
  placeholder_values: string[];
  nominal_values?: string[]; // lamps simulated at an assumed resistance
}

export interface OverlayItem {
  component_id: string;
  kind: ComponentKind;
  bbox: BBox;
  conf: number;
  polarity: Component["polarity"];
  terminals: Terminal[];
}

export interface DiffItem { check_id: string; components: string[]; violation_id: string }
export interface RedrawDiff { resolved: DiffItem[]; persisting: DiffItem[]; new: DiffItem[] }

export type AnalysisStatus =
  | "running" | "complete" | "needs_retake" | "needs_confirmation" | "abstained" | "error";

export interface AnalysisResult {
  submission_id: string;
  status: AnalysisStatus;
  warped_uri: string | null;
  overlay: OverlayItem[];
  netlist: Netlist | null;
  sim: SimResult | null;
  violations: Violation[];
  messages: FeedbackMessage[];
  abstain_reason: string | null;
  ambiguities: Ambiguity[];
  timings_ms: Record<string, number>;
  versions: Record<string, string>;
  parent_submission_id: string | null;
  redraw_diff: RedrawDiff | null;
}

export interface PipelineEvent {
  event: "node_finished" | "analysis_complete";
  node: string;
  payload: Record<string, unknown>;
}

export interface TutorOut { reply: string; hint_level: number; violation_id: string | null; done: boolean }

export interface CounterfactualOut {
  before: SimResult;
  after: SimResult;
  delta: Record<string, Record<string, number>>;
}

export type EditOp = "flip" | "remove" | "set_value" | "toggle_switch";

export interface PartEdit {
  component: string;
  op: EditOp;
  value?: number;
}
