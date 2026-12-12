import type { AnalysisResult, CounterfactualOut, EditOp, TutorOut } from "./types";

export const API = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}/v1${path}`, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

/** Pseudonymous student id kept on this device only (CLAUDE.md rule 7: no names). */
const ID_KEY = "circuitsight.student_id";

export function studentId(): string {
  const key = ID_KEY;
  let id = localStorage.getItem(key);
  if (!id || !/^stu_[A-Za-z0-9]{1,40}$/.test(id)) {
    const bytes = crypto.getRandomValues(new Uint8Array(9));
    id = "stu_" + Array.from(bytes, (b) => (b % 36).toString(36)).join("");
    localStorage.setItem(key, id);
  }
  return id;
}

export const createSession = () =>
  call<{ session_id: string }>("/sessions", json({ student_id: studentId() }));

/** Erase everything stored for this device's id, then forget the id. */
export async function deleteMyData(): Promise<void> {
  const id = localStorage.getItem(ID_KEY);
  if (!id) return;
  const res = await fetch(`${API}/v1/students/${id}`, { method: "DELETE" });
  if (!res.ok && res.status !== 404) throw new ApiError(res.status, res.statusText); // 404: nothing stored
  localStorage.removeItem(ID_KEY);
}

export function createSubmission(
  session: string,
  image: Blob,
  claims: string[],
  parent?: string | null,
) {
  const form = new FormData();
  form.append("image", image, "photo.jpg");
  form.append("claims", JSON.stringify(claims));
  if (parent) form.append("parent_submission_id", parent);
  return call<{ submission_id: string }>(`/sessions/${session}/submissions`, {
    method: "POST",
    body: form,
  });
}

export const getResult = (sid: string) => call<AnalysisResult>(`/submissions/${sid}`);
export const imageUrl = (sid: string) => `${API}/v1/submissions/${sid}/image?kind=warped`;
export const eventsUrl = (sid: string) => `${API}/v1/submissions/${sid}/events`;

export const confirm = (sid: string, answers: Record<string, string>) =>
  call<{ resumed: boolean }>(`/submissions/${sid}/confirmations`, json({ answers }));

export const tutor = (sid: string, text = "") =>
  call<TutorOut>(`/submissions/${sid}/tutor`, json({ text }));

export const counterfactual = (sid: string, op: EditOp, component: string, value?: number) =>
  call<CounterfactualOut>(`/submissions/${sid}/counterfactual`, json({ op, component, value }));
