import en from "@/messages/en.json";

// Strings live in messages/en.json so an Urdu layer can be added later (docs/10 §3).
type Key = keyof typeof en;

export function t(key: Key, vars: Record<string, string> = {}): string {
  return en[key].replace(/\{(\w+)\}/g, (_, k: string) => vars[k] ?? "");
}
