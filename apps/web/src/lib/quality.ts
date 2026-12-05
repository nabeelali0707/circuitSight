// Cheap client-side photo check (docs/10 §1.1): mean brightness + variance of the Laplacian.
// Advisory only: the server's quality gate decides.

export interface QualityTip {
  key: "capture.tip.dark" | "capture.tip.bright" | "capture.tip.blur" | "capture.tip.ok";
  brightness: number;
  contrast: number; // standard deviation of gray
  sharpness: number;
}

export function grayFromRGBA(rgba: Uint8ClampedArray): Float32Array {
  const g = new Float32Array(rgba.length / 4);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j++) {
    g[j] = 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
  }
  return g;
}

export function laplacianVariance(gray: Float32Array, w: number, h: number): number {
  let sum = 0;
  let sq = 0;
  let n = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const v = gray[i - w] + gray[i + w] + gray[i - 1] + gray[i + 1] - 4 * gray[i];
      sum += v;
      sq += v * v;
      n++;
    }
  }
  if (!n) return 0;
  const mean = sum / n;
  return sq / n - mean * mean;
}

export function assess(gray: Float32Array, w: number, h: number): QualityTip {
  let s = 0;
  let sq = 0;
  for (const v of gray) {
    s += v;
    sq += v * v;
  }
  const n = gray.length || 1;
  const brightness = s / n;
  const contrast = Math.sqrt(Math.max(0, sq / n - brightness * brightness));
  const sharpness = laplacianVariance(gray, w, h);
  // white paper is bright by design: only call it washed out when the ink has no contrast left
  const key =
    brightness < 60
      ? "capture.tip.dark"
      : brightness > 235 && contrast < 12
        ? "capture.tip.bright"
        : sharpness < 40
          ? "capture.tip.blur"
          : "capture.tip.ok";
  return { key, brightness, contrast, sharpness };
}

/** Assess an image source downscaled to ~320 px wide (fast enough per camera frame). */
export function assessSource(src: CanvasImageSource, sw: number, sh: number): QualityTip {
  const w = 320;
  const h = Math.max(1, Math.round((sh / sw) * w));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return { key: "capture.tip.ok", brightness: 0, contrast: 0, sharpness: 0 };
  ctx.drawImage(src, 0, 0, w, h);
  return assess(grayFromRGBA(ctx.getImageData(0, 0, w, h).data), w, h);
}
