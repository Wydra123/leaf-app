/** Helpers for drawing the Grad-CAM map. */

/** "Jet" colormap (blue → cyan → yellow → red) for v ∈ [0, 1]. */
export function jet(v: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, v));
  const ch = (x: number) => Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - x))));
  return [ch(3), ch(2), ch(1)];
}

/**
 * Bilinear interpolation of an h×w map to W×H ("half-pixel" convention, like cv2.resize / PIL),
 * then "jet" coloring. Returns ImageData ready to be drawn on a <canvas>.
 */
export function camToImageData(cam: number[][], W: number, H: number): ImageData {
  const h = cam.length;
  const w = cam[0]?.length ?? 0;
  const img = new ImageData(W, H);
  const out = img.data;
  if (h === 0 || w === 0) return img;

  // Precompute column coefficients (saves work in the inner loop).
  const x0s = new Int32Array(W);
  const x1s = new Int32Array(W);
  const fxs = new Float32Array(W);
  for (let X = 0; X < W; X++) {
    const sx = Math.min(w - 1, Math.max(0, ((X + 0.5) * w) / W - 0.5));
    const x0 = Math.floor(sx);
    x0s[X] = x0;
    x1s[X] = Math.min(w - 1, x0 + 1);
    fxs[X] = sx - x0;
  }

  // Color lookup table (LUT), 256 levels.
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) lut.set(jet(i / 255), i * 3);

  for (let Y = 0; Y < H; Y++) {
    const sy = Math.min(h - 1, Math.max(0, ((Y + 0.5) * h) / H - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(h - 1, y0 + 1);
    const fy = sy - y0;
    const r0 = cam[y0]!;
    const r1 = cam[y1]!;
    for (let X = 0; X < W; X++) {
      const x0 = x0s[X]!;
      const x1 = x1s[X]!;
      const fx = fxs[X]!;
      const top = r0[x0]! * (1 - fx) + r0[x1]! * fx;
      const bot = r1[x0]! * (1 - fx) + r1[x1]! * fx;
      const v = top * (1 - fy) + bot * fy;
      const li = Math.round(Math.min(1, Math.max(0, v)) * 255) * 3;
      const o = (Y * W + X) * 4;
      out[o] = lut[li]!;
      out[o + 1] = lut[li + 1]!;
      out[o + 2] = lut[li + 2]!;
      out[o + 3] = 255;
    }
  }
  return img;
}

/** CSS gradient for the legend, matching the jet colormap. */
export function jetCssGradient(steps = 10): string {
  const stops = Array.from({ length: steps + 1 }, (_, i) => {
    const [r, g, b] = jet(i / steps);
    return `rgb(${r},${g},${b}) ${(i / steps) * 100}%`;
  });
  return `linear-gradient(to right, ${stops.join(', ')})`;
}
