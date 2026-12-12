import type { LightState } from "@/lib/glow";
import { t } from "@/lib/i18n";
import { si } from "@/lib/palette";

/** One line per lamp or LED: on or off, with the current only when every value is known. */
export default function LightStatus({ lights, assumed }: { lights: LightState[]; assumed: string[] }) {
  if (!lights.length) return null;
  return (
    <section aria-label={t("light.title")} className="flex flex-col gap-2 rounded-2xl border border-line bg-card p-4">
      <ul className="flex flex-col gap-1">
        {lights.map((l) => (
          <li key={l.id} className="flex items-center gap-2 font-medium">
            <span aria-hidden className={`h-4 w-4 rounded-full border ${l.on ? "glow-dot border-amber-500" : "border-line"}`} />
            {l.on ? t("light.on", { id: l.id }) : t("light.off", { id: l.id })}
            {l.on && !assumed.length && <span className="font-mono text-sm text-muted">{si(l.amps, "A")}</span>}
          </li>
        ))}
      </ul>
      {assumed.length > 0 && <p className="text-sm text-muted">{t("light.assumed", { ids: assumed.join(", ") })}</p>}
    </section>
  );
}
