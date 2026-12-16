/**
 * Background removal for leaf photos. Two segmenters share the same output and post-processing:
 *
 *  - "ai" (default): ISNet (isnet-general-use, Dichotomous Image Segmentation), a neural network that
 *    finds the main object in the photo, run with onnxruntime-node. The weights (~170 MB) are not part of
 *    the repository: `npm run setup:bg-model` downloads them to bg-model/.
 *  - "color": classical color-based segmentation (no model needed), used as a fallback:
 *     1. background colors are estimated from the image border (k-means in CIE Lab on border pixels;
 *        small clusters and clearly green clusters, i.e. the leaf touching the edge, are ignored),
 *     2. every pixel gets a distance to the nearest background color (lightness down-weighted),
 *     3. Otsu's threshold on that distance separates leaf from background,
 *     4. cleanup: morphological opening/closing.
 *
 * Common post-processing: keep the leaf (largest connected regions), fill holes (e.g. pale lesions that
 * look like the background), and a sanity check on the leaf area.
 *
 * The mask is then upscaled bilinearly (soft edges) and used to blend the image with a fill color.
 * The frame is never cropped, so the geometry stays identical to the original photo and Grad-CAM
 * computed on the background-free input lines up with the original image.
 */
import fs from 'node:fs';
import ort from 'onnxruntime-node';
import sharp, { type Sharp } from 'sharp';

/** Longer side of the working copy used for segmentation. */
const WORK_SIZE = 384;
/** Minimum Lab distance that may count as "different from the background". */
const MIN_THRESHOLD = 10;
/** Allowed leaf area (fraction of the image) for the result to be trusted. */
const MIN_FOREGROUND = 0.02;
const MAX_FOREGROUND = 0.97;
/** Weight of the lightness difference (lower = shadows are more likely to be background). */
const L_WEIGHT = 0.5;

export interface Mask {
  width: number;
  height: number;
  /** 0 = background, 255 = leaf (soft values at the edges). */
  data: Uint8Array;
}

export interface Segmentation {
  /** Mask at working resolution, always returned (also when not applied), for the control view. */
  mask: Mask;
  applied: boolean;
  /** Why removal was not applied (only when applied = false). */
  reason?: string;
  foregroundRatio: number;
  /** Method that produced this mask (differs from the requested one after a fallback). */
  methodUsed?: SegmentationMethod;
  /** Extra information for the control view, e.g. why a fallback was used. */
  note?: string;
}

export type SegmentationMethod = 'ai' | 'color';

/** Something that turns an encoded photo into a leaf mask. */
export interface Segmenter {
  readonly method: SegmentationMethod;
  readonly label: string;
  segment(image: Buffer): Promise<Segmentation>;
}

/** Classical color-based segmenter (always available). */
export const colorSegmenter: Segmenter = {
  method: 'color',
  label: 'Color-based (classic)',
  segment: async (image) => ({ ...(await segmentLeaf(image)), methodUsed: 'color' }),
};

/** RGB pixels as a tightly packed 3-channel buffer (grayscale is expanded to RGB). */
export async function toRgb(pipeline: Sharp): Promise<{ data: Uint8Array; width: number; height: number }> {
  const { data, info } = await pipeline.raw().toBuffer({ resolveWithObject: true });
  const { width, height, channels } = info;
  if (channels === 3) return { data, width, height };
  const out = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    for (let c = 0; c < 3; c++) out[i * 3 + c] = channels >= 3 ? data[i * channels + c]! : data[i * channels]!;
  }
  return { data: out, width, height };
}

/** Segments the leaf in an encoded image (EXIF orientation is applied). */
export async function segmentLeaf(image: Buffer): Promise<Segmentation> {
  const work = await toRgb(
    sharp(image)
      .rotate()
      .removeAlpha()
      .resize(WORK_SIZE, WORK_SIZE, { fit: 'inside', kernel: 'linear' })
      .blur(0.8),
  );
  return segmentRgb(work.data, work.width, work.height);
}

/** Segmentation on raw RGB pixels (exported for tests). */
export function segmentRgb(rgb: Uint8Array, width: number, height: number): Segmentation {
  const n = width * height;
  const lab = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) rgbToLab(rgb[i * 3]!, rgb[i * 3 + 1]!, rgb[i * 3 + 2]!, lab, i * 3);

  // 1. Background colors from the border.
  const border = Math.max(2, Math.round(0.03 * Math.min(width, height)));
  const borderIdx: number[] = [];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (x < border || y < border || x >= width - border || y >= height - border) borderIdx.push(y * width + x);
    }
  }
  const centers = backgroundCenters(lab, borderIdx);

  // 2. Distance to the nearest background color.
  const dist = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let best = Infinity;
    for (const c of centers) {
      const dL = (lab[i * 3]! - c[0]) * L_WEIGHT;
      const da = lab[i * 3 + 1]! - c[1];
      const db = lab[i * 3 + 2]! - c[2];
      const d = dL * dL + da * da + db * db;
      if (d < best) best = d;
    }
    dist[i] = Math.sqrt(best);
  }

  // 3. Otsu threshold.
  const threshold = Math.max(MIN_THRESHOLD, otsu(dist, 100));
  let mask: Uint8Array = new Uint8Array(n);
  for (let i = 0; i < n; i++) mask[i] = dist[i]! > threshold ? 1 : 0;

  // 4. Cleanup.
  mask = dilate(erode(mask, width, height), width, height); // opening: removes specks
  mask = erode(dilate(dilate(mask, width, height), width, height), width, height); // closing: bridges gaps
  mask = erode(mask, width, height);
  mask = keepMainRegions(mask, width, height);
  mask = fillHoles(mask, width, height);
  mask = dilate(mask, width, height);

  const data = new Uint8Array(n);
  for (let i = 0; i < n; i++) data[i] = mask[i] ? 255 : 0;
  return finish(data, mask, width, height);
}

/** Leaf-area sanity check shared by all segmenters. `binary` is the hard (0/1) leaf mask. */
function finish(data: Uint8Array, binary: Uint8Array, width: number, height: number): Segmentation {
  let fg = 0;
  for (let i = 0; i < binary.length; i++) fg += binary[i]!;
  const foregroundRatio = fg / binary.length;
  const result: Segmentation = { mask: { width, height, data }, applied: true, foregroundRatio };
  if (foregroundRatio < MIN_FOREGROUND) {
    return { ...result, applied: false, reason: 'No leaf could be separated from the background (almost nothing differs from it).' };
  }
  if (foregroundRatio > MAX_FOREGROUND) {
    return { ...result, applied: false, reason: 'The leaf fills almost the whole image, so there is no background to remove.' };
  }
  return result;
}

/**
 * Blends an RGB image with a fill color using the mask (upscaled bilinearly to the image size).
 * out = pixel·m + fill·(1 − m), m ∈ [0, 1].
 */
export async function applyMask(
  rgb: Uint8Array,
  width: number,
  height: number,
  mask: Mask,
  fill: [number, number, number],
): Promise<Uint8Array> {
  const alpha = await resizeMask(mask, width, height);
  const out = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    const m = alpha[i]! / 255;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = Math.round(rgb[i * 3 + c]! * m + fill[c]! * (1 - m));
  }
  return out;
}

/** Mask upscaled/downscaled to width×height with bilinear interpolation (soft edges). */
export async function resizeMask(mask: Mask, width: number, height: number): Promise<Uint8Array> {
  if (mask.width === width && mask.height === height) return mask.data;
  const { data } = await sharp(mask.data, { raw: { width: mask.width, height: mask.height, channels: 1 } })
    .resize(width, height, { fit: 'fill', kernel: 'linear' })
    // sharp outputs a single-channel input as 3-channel sRGB by default; keep one channel.
    .extractChannel(0)
    .raw()
    .toBuffer({ resolveWithObject: true });
  if (data.length !== width * height) throw new Error(`resizeMask: expected ${width * height} bytes, got ${data.length}`);
  return data;
}

// ---- ISNet (neural) segmenter -----------------------------------------------------------------

/** Input size of isnet-general-use. */
const ISNET_SIZE = 1024;
/** Longer side of the mask kept after ISNet (enough for the 224×224 model input and the preview). */
const ISNET_MASK_SIZE = 512;

/**
 * ISNet (isnet-general-use) salient-object segmentation. Preprocessing follows the reference
 * implementation (rembg): RGB resized to 1024×1024 (Lanczos), divided by the image maximum,
 * minus 0.5 (std 1); the output map is min-max normalized to 0–1.
 */
export class IsnetSegmenter implements Segmenter {
  readonly method = 'ai' as const;
  readonly label = 'AI (ISNet)';

  private constructor(
    private readonly session: ort.InferenceSession,
    private readonly inputName: string,
    private readonly outputName: string,
  ) {}

  /** Loads the ONNX weights; returns null when the file does not exist. */
  static async load(modelPath: string): Promise<IsnetSegmenter | null> {
    if (!fs.existsSync(modelPath)) return null;
    const session = await ort.InferenceSession.create(modelPath);
    return new IsnetSegmenter(session, session.inputNames[0]!, session.outputNames[0]!);
  }

  async segment(image: Buffer): Promise<Segmentation> {
    const S = ISNET_SIZE;
    const base = sharp(image).rotate().removeAlpha();
    const meta = await base.clone().metadata();
    const ow = meta.width ?? 1;
    const oh = meta.height ?? 1;
    const swap = (meta.orientation ?? 1) >= 5;
    const srcW = swap ? oh : ow;
    const srcH = swap ? ow : oh;

    const { data } = await toRgb(base.resize(S, S, { fit: 'fill', kernel: 'lanczos3' }));
    let max = 1e-6;
    for (const v of data) if (v > max) max = v;
    const plane = S * S;
    const x = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      for (let c = 0; c < 3; c++) x[c * plane + i] = data[i * 3 + c]! / max - 0.5;
    }

    const out = await this.session.run({ [this.inputName]: new ort.Tensor('float32', x, [1, 3, S, S]) }, [this.outputName]);
    const pred = out[this.outputName]!.data as Float32Array;
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < plane; i++) {
      const v = pred[i]!;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const prob = new Uint8Array(plane);
    const span = hi - lo || 1;
    for (let i = 0; i < plane; i++) prob[i] = Math.round(((pred[i]! - lo) / span) * 255);

    // Back to the photo's aspect ratio (longer side ISNET_MASK_SIZE).
    const scale = Math.min(1, ISNET_MASK_SIZE / Math.max(srcW, srcH));
    const w = Math.max(1, Math.round(srcW * scale));
    const h = Math.max(1, Math.round(srcH * scale));
    const soft = await resizeMask({ width: S, height: S, data: prob }, w, h);
    return refineSoftMask(soft, w, h);
  }
}

/**
 * Default "ai" segmenter: ISNet, with a fallback to the color-based mask when ISNet clearly missed part of
 * the leaf (its leaf area is less than half of the color-based one). ISNet occasionally picks only the most
 * "salient" part of a large leaf (e.g. a dry, dark patch); the color-based mask is cheap (~0.1 s) to compute
 * alongside. The color-based mask tends to include shadows, so a smaller ISNet area alone is not suspicious.
 */
export class AutoSegmenter implements Segmenter {
  readonly method = 'ai' as const;
  readonly label = 'AI (ISNet)';

  constructor(
    private readonly ai: Segmenter,
    private readonly fallback: Segmenter = colorSegmenter,
  ) {}

  async segment(image: Buffer): Promise<Segmentation> {
    const [ai, color] = await Promise.all([this.ai.segment(image), this.fallback.segment(image)]);
    if (color.applied && ai.foregroundRatio < 0.5 * color.foregroundRatio) {
      return {
        ...color,
        methodUsed: 'color',
        note:
          `ISNet found only ${Math.round(ai.foregroundRatio * 100)}% of the image as leaf versus ` +
          `${Math.round(color.foregroundRatio * 100)}% for the color-based method, so the color-based mask was used.`,
      };
    }
    return { ...ai, methodUsed: 'ai' };
  }
}

/**
 * Post-processing of a soft (0–255) mask: threshold at 50%, keep the leaf, fill holes. Inside the leaf the mask
 * is fully opaque, a 1-px ring around it keeps the soft values (smooth edges), everything else is background.
 */
export function refineSoftMask(soft: Uint8Array, w: number, h: number): Segmentation {
  let binary: Uint8Array = new Uint8Array(w * h);
  for (let i = 0; i < binary.length; i++) binary[i] = soft[i]! >= 128 ? 1 : 0;
  binary = keepMainRegions(binary, w, h);
  binary = fillHoles(binary, w, h);
  const ring = dilate(binary, w, h);
  const data = new Uint8Array(w * h);
  for (let i = 0; i < data.length; i++) data[i] = binary[i] ? 255 : ring[i] ? soft[i]! : 0;
  return finish(data, binary, w, h);
}

// ---------------------------------------------------------------------------------------------

/** k-means (k ≤ 3) on border pixels; drops small clusters and green (leaf-like) clusters. */
function backgroundCenters(lab: Float32Array, idx: number[]): [number, number, number][] {
  const step = Math.max(1, Math.floor(idx.length / 3000));
  const pts: [number, number, number][] = [];
  for (let k = 0; k < idx.length; k += step) {
    const i = idx[k]!;
    pts.push([lab[i * 3]!, lab[i * 3 + 1]!, lab[i * 3 + 2]!]);
  }

  // Deterministic init: lightness quantiles.
  const sorted = [...pts].sort((a, b) => a[0] - b[0]);
  const K = 3;
  let centers: [number, number, number][] = Array.from({ length: K }, (_, k) => [
    ...sorted[Math.min(sorted.length - 1, Math.floor(((k + 0.5) / K) * sorted.length))]!,
  ] as [number, number, number]);
  const assign = new Int32Array(pts.length);

  for (let iter = 0; iter < 15; iter++) {
    for (let p = 0; p < pts.length; p++) {
      let best = 0;
      let bestD = Infinity;
      for (let k = 0; k < centers.length; k++) {
        const d = sq(pts[p]!, centers[k]!);
        if (d < bestD) {
          bestD = d;
          best = k;
        }
      }
      assign[p] = best;
    }
    const sums = centers.map(() => [0, 0, 0, 0]);
    for (let p = 0; p < pts.length; p++) {
      const s = sums[assign[p]!]!;
      s[0]! += pts[p]![0];
      s[1]! += pts[p]![1];
      s[2]! += pts[p]![2];
      s[3]! += 1;
    }
    centers = centers.map((c, k) => {
      const s = sums[k]!;
      return s[3]! > 0 ? [s[0]! / s[3]!, s[1]! / s[3]!, s[2]! / s[3]!] : c;
    });
  }

  const counts = centers.map(() => 0);
  for (let p = 0; p < pts.length; p++) counts[assign[p]!]! += 1;
  const clusters = centers.map((c, k) => ({ c, w: counts[k]! / pts.length }));

  const isGreen = (c: [number, number, number]) => c[1] < -10 && Math.hypot(c[1], c[2]) > 15;
  let kept = clusters.filter((x) => x.w >= 0.1 && !isGreen(x.c));
  if (kept.length === 0) kept = clusters.filter((x) => x.w >= 0.1);
  if (kept.length === 0) kept = clusters;
  return kept.map((x) => x.c);
}

function sq(a: [number, number, number], b: [number, number, number]): number {
  return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
}

/** Otsu's threshold on values clipped to [0, max]. */
function otsu(values: Float32Array, max: number): number {
  const bins = 256;
  const hist = new Float64Array(bins);
  for (const v of values) hist[Math.min(bins - 1, Math.floor((Math.min(v, max) / max) * (bins - 1)))]! += 1;
  const total = values.length;
  let sumAll = 0;
  for (let i = 0; i < bins; i++) sumAll += i * hist[i]!;
  let sumB = 0;
  let wB = 0;
  let best = 0;
  let bestVar = -1;
  for (let t = 0; t < bins; t++) {
    wB += hist[t]!;
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t]!;
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) ** 2;
    if (between > bestVar) {
      bestVar = between;
      best = t;
    }
  }
  return ((best + 0.5) / (bins - 1)) * max;
}

function erode(m: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(m.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 1;
      for (let dy = -1; dy <= 1 && v; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy;
          const xx = x + dx;
          // Outside the image counts as "same as the pixel", so the leaf touching the edge is not eaten.
          if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
          if (!m[yy * w + xx]) {
            v = 0;
            break;
          }
        }
      }
      out[y * w + x] = v && m[y * w + x] ? 1 : 0;
    }
  }
  return out;
}

function dilate(m: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(m.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let dy = -1; dy <= 1 && !v; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy;
          const xx = x + dx;
          if (yy >= 0 && yy < h && xx >= 0 && xx < w && m[yy * w + xx]) {
            v = 1;
            break;
          }
        }
      }
      out[y * w + x] = v;
    }
  }
  return out;
}

/** Keeps the largest connected region plus regions at least 15% of its size (8-connectivity). */
function keepMainRegions(m: Uint8Array, w: number, h: number): Uint8Array {
  const labels = new Int32Array(m.length);
  const sizes: number[] = [0];
  const queue = new Int32Array(m.length);
  let next = 1;
  for (let s = 0; s < m.length; s++) {
    if (!m[s] || labels[s]) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = s;
    labels[s] = next;
    let size = 0;
    while (head < tail) {
      const i = queue[head++]!;
      size++;
      const x = i % w;
      const y = (i - x) / w;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          const yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
          const j = yy * w + xx;
          if (m[j] && !labels[j]) {
            labels[j] = next;
            queue[tail++] = j;
          }
        }
      }
    }
    sizes.push(size);
    next++;
  }
  const largest = Math.max(0, ...sizes);
  const keep = sizes.map((s) => s > 0 && s >= 0.15 * largest);
  const out = new Uint8Array(m.length);
  for (let i = 0; i < m.length; i++) out[i] = keep[labels[i]!] ? 1 : 0;
  return out;
}

/** Background pixels not reachable from the image border are holes inside the leaf → leaf. */
function fillHoles(m: Uint8Array, w: number, h: number): Uint8Array {
  const reached = new Uint8Array(m.length);
  const queue = new Int32Array(m.length);
  let tail = 0;
  const push = (i: number) => {
    if (!m[i] && !reached[i]) {
      reached[i] = 1;
      queue[tail++] = i;
    }
  };
  for (let x = 0; x < w; x++) {
    push(x);
    push((h - 1) * w + x);
  }
  for (let y = 0; y < h; y++) {
    push(y * w);
    push(y * w + w - 1);
  }
  let head = 0;
  while (head < tail) {
    const i = queue[head++]!;
    const x = i % w;
    if (x > 0) push(i - 1);
    if (x < w - 1) push(i + 1);
    if (i >= w) push(i - w);
    if (i < (h - 1) * w) push(i + w);
  }
  const out = new Uint8Array(m.length);
  for (let i = 0; i < m.length; i++) out[i] = reached[i] ? 0 : 1;
  return out;
}

// ---- sRGB ↔ CIE Lab (D65) -------------------------------------------------------------------

const LIN = new Float32Array(256).map((_, v) => {
  const c = v / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});

function fLab(t: number): number {
  return t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116;
}

function rgbToLab(r: number, g: number, b: number, out: Float32Array, o: number): void {
  const R = LIN[r]!;
  const G = LIN[g]!;
  const B = LIN[b]!;
  const X = (0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047;
  const Y = 0.2126 * R + 0.7152 * G + 0.0722 * B;
  const Z = (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883;
  const fx = fLab(X);
  const fy = fLab(Y);
  const fz = fLab(Z);
  out[o] = 116 * fy - 16;
  out[o + 1] = 500 * (fx - fy);
  out[o + 2] = 200 * (fy - fz);
}
