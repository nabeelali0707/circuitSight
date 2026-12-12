"use client";

import { useParams, useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { createSubmission, imageUrl } from "@/lib/api";
import { t } from "@/lib/i18n";
import { assessSource, type QualityTip } from "@/lib/quality";

const CLAIM_CHIPS = ["V(R1) = 3 V", "I = 20 mA", "LED is on", "LED is off"];

export default function Capture() {
  const { token } = useParams<{ token: string }>();
  const parent = useSearchParams().get("parent");
  const router = useRouter();

  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [photo, setPhoto] = useState<Blob | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [tip, setTip] = useState<QualityTip | null>(null);
  const [claims, setClaims] = useState<string[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((tr) => tr.stop());
    streamRef.current = null;
    setCameraOn(false);
  }, []);

  // Next keeps this page alive in the background, so leaving it must clear the sent photo:
  // otherwise "New photo" comes back to a button stuck on "Uploading…".
  useEffect(
    () => () => {
      stopCamera();
      setPhoto(null);
      setPreview(null);
      setTip(null);
      setClaims([]);
      setBusy(false);
    },
    [stopCamera],
  );

  useEffect(() => {
    if (!preview) return;
    return () => URL.revokeObjectURL(preview);
  }, [preview]);

  // live tips from the camera feed, twice a second
  useEffect(() => {
    if (!cameraOn) return;
    const id = window.setInterval(() => {
      const v = videoRef.current;
      if (v && v.videoWidth) setTip(assessSource(v, v.videoWidth, v.videoHeight));
    }, 500);
    return () => window.clearInterval(id);
  }, [cameraOn]);

  async function startCamera() {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 } },
        audio: false,
      });
      streamRef.current = stream;
      setCameraOn(true);
      setPhoto(null);
      setPreview(null);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play();
        }
      });
    } catch {
      setError("I can't open the camera. You can upload a photo instead.");
    }
  }

  function snap() {
    const v = videoRef.current;
    if (!v || !v.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = v.videoWidth;
    canvas.height = v.videoHeight;
    canvas.getContext("2d")?.drawImage(v, 0, 0);
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        setTip(assessSource(canvas, canvas.width, canvas.height));
        setPhoto(blob);
        setPreview(URL.createObjectURL(blob));
        stopCamera();
      },
      "image/jpeg",
      0.92,
    );
  }

  function onFile(file: File | undefined) {
    if (!file) return;
    stopCamera();
    setPhoto(file);
    const url = URL.createObjectURL(file);
    setPreview(url);
    const img = new Image();
    img.onload = () => setTip(assessSource(img, img.naturalWidth, img.naturalHeight));
    img.src = url;
  }

  function addClaim(text: string) {
    const c = text.trim();
    if (c && !claims.includes(c) && claims.length < 10) setClaims([...claims, c]);
    setDraft("");
  }

  async function submit() {
    if (!photo) return;
    setBusy(true);
    setError(null);
    try {
      const { submission_id } = await createSubmission(token, photo, claims, parent);
      router.push(`/s/${token}/sub/${submission_id}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : t("state.error"));
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto flex max-w-2xl flex-col gap-5 px-4 py-6">
      <h1 className="text-2xl font-bold">{t("capture.title")}</h1>
      {parent && <p className="rounded-lg bg-card p-3 text-sm">{t("capture.redraw")}</p>}

      <div className="relative mx-auto aspect-[3/4] max-h-[60dvh] w-full overflow-hidden rounded-2xl border border-line bg-black/90">
        {cameraOn && (
          <video ref={videoRef} playsInline muted className="absolute inset-0 h-full w-full object-cover" />
        )}
        {!cameraOn && preview && (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={preview} alt="Your photo" className="absolute inset-0 h-full w-full object-contain" />
        )}
        {parent && (cameraOn || !preview) && (
          // ghost of the previous drawing for alignment (docs/10 §1.4)
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={imageUrl(parent)}
            alt=""
            aria-hidden
            className="pointer-events-none absolute inset-0 h-full w-full object-contain opacity-25"
          />
        )}
        {cameraOn && (
          <div aria-hidden className="pointer-events-none absolute inset-[8%] rounded-xl border-2 border-dashed border-white/70" />
        )}
        {!cameraOn && !preview && (
          <p className="absolute inset-0 grid place-items-center p-6 text-center text-white/70">
            Plain paper, dark pen, good light, the whole circuit in the frame.
          </p>
        )}
        {tip && (
          <p
            role="status"
            className={`absolute bottom-3 left-3 right-3 rounded-lg px-3 py-2 text-sm font-medium ${
              tip.key === "capture.tip.ok" ? "bg-emerald-700/90 text-white" : "bg-amber-500/95 text-black"
            }`}
          >
            {tip.key === "capture.tip.ok" ? "✔ " : "⚠ "}
            {t(tip.key)}
          </p>
        )}
      </div>

      <div className="flex flex-wrap gap-3">
        {cameraOn ? (
          <button className="btn btn-primary" onClick={snap}>Take photo</button>
        ) : (
          <button className="btn btn-ghost" onClick={startCamera}>
            {preview ? t("capture.retake") : t("capture.camera")}
          </button>
        )}
        <label className="btn btn-ghost cursor-pointer">
          {t("capture.upload")}
          <input
            type="file"
            accept="image/jpeg,image/png,image/heic,image/heif,image/webp"
            className="sr-only"
            onChange={(e) => onFile(e.target.files?.[0])}
          />
        </label>
      </div>

      <section className="flex flex-col gap-2">
        <label htmlFor="claim" className="font-semibold">{t("capture.claims")}</label>
        <div className="flex flex-wrap gap-2">
          {CLAIM_CHIPS.map((c) => (
            <button key={c} type="button" className="rounded-full border border-line bg-card px-3 py-1 font-mono text-sm" onClick={() => setDraft(c)}>
              {c}
            </button>
          ))}
        </div>
        <form
          className="flex gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            addClaim(draft);
          }}
        >
          <input
            id="claim"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder={t("capture.claims.hint")}
            maxLength={120}
            className="min-h-11 flex-1 rounded-xl border border-line bg-card px-3 font-mono"
          />
          <button className="btn btn-ghost" type="submit">{t("capture.claims.add")}</button>
        </form>
        {claims.length > 0 && (
          <ul className="flex flex-wrap gap-2">
            {claims.map((c) => (
              <li key={c} className="flex items-center gap-1 rounded-full bg-accent/15 px-3 py-1 font-mono text-sm">
                {c}
                <button aria-label={`Remove ${c}`} className="px-1" onClick={() => setClaims(claims.filter((x) => x !== c))}>
                  ×
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      {error && <p role="alert" className="text-red-700 dark:text-red-400">{error}</p>}
      <button className="btn btn-primary py-4 text-lg" disabled={!photo || busy} onClick={submit}>
        {busy ? t("capture.submitting") : t("capture.submit")}
      </button>
    </main>
  );
}
