/**
 * ONNX model loading and prediction, following the contract in model/README.md exactly.
 *
 * Everything model-specific (input size, mean/std, classes, threshold) is read from
 * model_meta.json and from the ONNX session metadata, so swapping the model
 * = replacing model.onnx + model_meta.json.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import ort from 'onnxruntime-node';
import sharp from 'sharp';
import {
  applyMask,
  colorSegmenter,
  resizeMask,
  toRgb,
  type Mask,
  type SegmentationMethod,
  type Segmenter,
} from './background.js';

/**
 * What replaces the background:
 * - plantvillage: average background color of PlantVillage photos (measured on 60 images, 4 per class),
 *   i.e. the leaf is put on a background like the one the model was trained on,
 * - own: the average color of this photo's own background (keeps the photo's color balance),
 * - neutral: ImageNet mean used for normalization (≈ 0 after normalization),
 * - black, white.
 */
export const BACKGROUND_FILLS = ['plantvillage', 'own', 'neutral', 'black', 'white'] as const;
export type BackgroundFill = (typeof BACKGROUND_FILLS)[number];
export const PLANTVILLAGE_BACKGROUND: [number, number, number] = [140, 129, 135];

export interface PredictOptions {
  /** Remove the background before the image goes to the model (default true). */
  removeBackground?: boolean;
  /** What replaces the background (default "plantvillage"). */
  fill?: BackgroundFill;
  /** How the leaf is separated from the background (default: the color-based segmenter). */
  segmenter?: Segmenter;
}

export interface BackgroundInfo {
  requested: boolean;
  applied: boolean;
  reason: string | null;
  /** Segmentation method used (null when removal was not requested). */
  method: SegmentationMethod | null;
  methodLabel: string | null;
  /** E.g. why the color-based fallback was used. */
  note: string | null;
  fill: BackgroundFill;
  fillColor: [number, number, number];
  /** Leaf area as a fraction of the image (null when removal was not requested). */
  foregroundRatio: number | null;
  /** Control view: the photo with the background removed, as the model sees it (data URL, JPEG). */
  cutout: string | null;
  /** Control view: the segmentation mask, white = leaf (data URL, PNG). */
  mask: string | null;
}

/** Longer side of the control-view cutout image. */
const PREVIEW_SIZE = 640;

export interface ClassMeta {
  index: number;
  /** Class name exactly as in the dataset, e.g. "Tomato_Late_blight". */
  id: string;
  name_pl?: string;
  healthy: boolean;
  test_f1?: number;
}

export interface ModelMeta {
  model: string;
  model_display_name: string;
  pretrained_imagenet?: boolean;
  n_params: number;
  trained_on?: string;
  metrics_test?: Record<string, number>;
  input: {
    name: string;
    shape: (number | null)[];
    dtype?: string;
    layout?: string;
    color?: string;
    resize?: string;
    scale?: string;
    mean: number[];
    std: number[];
  };
  outputs?: Record<string, { shape: (number | null)[]; desc?: string }>;
  classes: ClassMeta[];
  low_confidence_threshold: number;
}

export interface ClassScore {
  index: number;
  /** Class name exactly as in the dataset. */
  name: string;
  healthy: boolean;
  probability: number;
}

export interface RawOutput {
  /** All probabilities, ordered by classes[].index. */
  probs: number[];
  top1Index: number;
  /** Raw CAM of the top-1 class (h×w, row-major), not normalized. */
  camRaw: number[][];
}

export interface Prediction {
  top3: ClassScore[];
  top1: ClassScore;
  uncertain: boolean;
  healthy: boolean;
  threshold: number;
  /** CAM of the top-1 class normalized to 0–1 (h×w, row-major). */
  cam: number[][];
  camSize: { height: number; width: number };
  timeMs: number;
  timing: { preprocessMs: number; backgroundMs: number; inferenceMs: number };
  image: { width: number; height: number };
  background: BackgroundInfo;
}

const PROBS_OUTPUT = 'probs';
const CAMS_OUTPUT = 'cams';

export class LeafModel {
  private constructor(
    readonly dir: string,
    readonly meta: ModelMeta,
    private readonly session: ort.InferenceSession,
    /** Classes sorted by index (position = index in the probs output). */
    private readonly classes: ClassMeta[],
    readonly inputName: string,
    readonly height: number,
    readonly width: number,
  ) {}

  /** Loads model.onnx and model_meta.json from `dir` (called once at startup). */
  static async load(dir: string): Promise<LeafModel> {
    const metaPath = path.join(dir, 'model_meta.json');
    const onnxPath = path.join(dir, 'model.onnx');
    const meta = JSON.parse(await fs.readFile(metaPath, 'utf8')) as ModelMeta;
    validateMeta(meta);

    const session = await ort.InferenceSession.create(onnxPath);
    const inputName = session.inputNames.includes(meta.input.name) ? meta.input.name : session.inputNames[0]!;
    for (const out of [PROBS_OUTPUT, CAMS_OUTPUT]) {
      if (!session.outputNames.includes(out)) {
        throw new Error(`Model ${onnxPath} has no "${out}" output (it has: ${session.outputNames.join(', ')})`);
      }
    }

    const shape = meta.input.shape;
    const height = Number(shape[2] ?? 224);
    const width = Number(shape[3] ?? 224);
    const classes = [...meta.classes].sort((a, b) => a.index - b.index);
    return new LeafModel(dir, meta, session, classes, inputName, height, width);
  }

  get numClasses(): number {
    return this.classes.length;
  }

  /**
   * Image preprocessing exactly per the contract (README, steps 1–3), without background removal:
   * rotate by EXIF → drop alpha → resize to H×W without keeping aspect ratio (bilinear)
   * → (x/255 − mean)/std → NCHW (R plane, then G, then B).
   */
  async preprocess(image: Buffer): Promise<{ tensor: Float32Array; width: number; height: number }> {
    const { rgb, width, height } = await this.resizeForModel(image);
    return { tensor: this.normalize(rgb), width, height };
  }

  /** Step 1 of the contract: EXIF rotation, no alpha, H×W "fill" bilinear resize → packed RGB. */
  private async resizeForModel(image: Buffer): Promise<{ rgb: Uint8Array; width: number; height: number }> {
    const base = sharp(image, { failOn: 'error' }).rotate();
    const oriented = await base.clone().metadata();
    // metadata() reports dimensions before rotation — swap them for orientations 5–8.
    const swap = (oriented.orientation ?? 1) >= 5;
    const width = (swap ? oriented.height : oriented.width) ?? 0;
    const height = (swap ? oriented.width : oriented.height) ?? 0;

    const { data } = await toRgb(base.removeAlpha().resize(this.width, this.height, { fit: 'fill', kernel: 'linear' }));
    return { rgb: data, width, height };
  }

  /** Steps 2–3 of the contract: (x/255 − mean)/std, NCHW (R plane, then G, then B). */
  private normalize(rgb: Uint8Array): Float32Array {
    const { mean, std } = this.meta.input;
    const plane = this.height * this.width;
    const x = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      for (let c = 0; c < 3; c++) x[c * plane + i] = (rgb[i * 3 + c]! / 255 - mean[c]!) / std[c]!;
    }
    return x;
  }

  /**
   * RGB color used in place of the background. "own" depends on the photo and is computed in predict();
   * here it falls back to the PlantVillage color.
   */
  fillColor(fill: BackgroundFill): [number, number, number] {
    if (fill === 'black') return [0, 0, 0];
    if (fill === 'white') return [255, 255, 255];
    if (fill === 'neutral') {
      const m = this.meta.input.mean;
      return [Math.round(m[0]! * 255), Math.round(m[1]! * 255), Math.round(m[2]! * 255)];
    }
    return PLANTVILLAGE_BACKGROUND;
  }

  /** Runs the model on a preprocessed tensor and returns the raw outputs. */
  async run(tensor: Float32Array): Promise<RawOutput & { camH: number; camW: number }> {
    const input = new ort.Tensor('float32', tensor, [1, 3, this.height, this.width]);
    const out = await this.session.run({ [this.inputName]: input });
    const probsT = out[PROBS_OUTPUT]!;
    const camsT = out[CAMS_OUTPUT]!;
    const probs = Array.from(probsT.data as Float32Array);

    let top1Index = 0;
    for (let k = 1; k < probs.length; k++) if (probs[k]! > probs[top1Index]!) top1Index = k;

    const [, , camH = 7, camW = 7] = camsT.dims;
    const cams = camsT.data as Float32Array;
    const off = top1Index * camH * camW;
    const camRaw: number[][] = [];
    for (let r = 0; r < camH; r++) {
      camRaw.push(Array.from(cams.subarray(off + r * camW, off + (r + 1) * camW)));
    }
    return { probs, top1Index, camRaw, camH, camW };
  }

  /**
   * Full pipeline: image buffer → API result.
   * With background removal, the image is first prepared exactly per the contract (224×224 "fill"),
   * then background pixels are replaced with the fill color using the leaf mask. The frame is not
   * cropped, so the CAM still lines up with the original photo.
   */
  async predict(image: Buffer, options: PredictOptions = {}): Promise<Prediction> {
    const removeBackground = options.removeBackground ?? true;
    const fill = options.fill ?? 'plantvillage';
    let fillColor = this.fillColor(fill);

    const t0 = performance.now();
    const { rgb, width, height } = await this.resizeForModel(image);
    const tPre = performance.now();

    let input = rgb;
    const background: BackgroundInfo = {
      requested: removeBackground,
      applied: false,
      reason: null,
      method: null,
      methodLabel: null,
      note: null,
      fill,
      fillColor,
      foregroundRatio: null,
      cutout: null,
      mask: null,
    };
    if (removeBackground) {
      const segmenter = options.segmenter ?? colorSegmenter;
      const seg = await segmenter.segment(image);
      background.method = seg.methodUsed ?? segmenter.method;
      background.methodLabel = background.method === segmenter.method ? segmenter.label : colorSegmenter.label;
      background.note = seg.note ?? null;
      background.applied = seg.applied;
      background.reason = seg.reason ?? null;
      background.foregroundRatio = seg.foregroundRatio;
      if (seg.applied) {
        const mask224 = await resizeMask(seg.mask, this.width, this.height);
        if (fill === 'own') fillColor = meanBackgroundColor(rgb, mask224) ?? fillColor;
        background.fillColor = fillColor;
        input = await applyMask(rgb, this.width, this.height, seg.mask, fillColor);
      }
      const previews = await controlImages(image, seg.applied ? seg.mask : null, seg.mask, fillColor);
      background.cutout = previews.cutout;
      background.mask = previews.mask;
    }
    const tBg = performance.now();

    const tensor = this.normalize(input);
    const t1 = performance.now();
    const { probs, top1Index, camRaw, camH, camW } = await this.run(tensor);
    const t2 = performance.now();

    const scores: ClassScore[] = probs.map((p, i) => this.score(i, p));
    const top3 = [...scores].sort((a, b) => b.probability - a.probability).slice(0, 3);
    const top1 = scores[top1Index]!;
    const threshold = this.meta.low_confidence_threshold;

    return {
      top3,
      top1,
      uncertain: top1.probability < threshold,
      healthy: top1.healthy,
      threshold,
      cam: normalizeCam(camRaw),
      camSize: { height: camH, width: camW },
      timeMs: round(t2 - t0),
      timing: {
        preprocessMs: round(tPre - t0 + (t1 - tBg)),
        backgroundMs: round(tBg - tPre),
        inferenceMs: round(t2 - t1),
      },
      image: { width, height },
      background,
    };
  }

  private score(i: number, probability: number): ClassScore {
    const c = this.classes[i];
    return {
      index: i,
      name: c?.id ?? `class_${i}`,
      healthy: c?.healthy ?? false,
      probability,
    };
  }

  /** Model information for GET /api/model. */
  info() {
    const m = this.meta;
    return {
      model: m.model,
      name: m.model_display_name,
      nParams: m.n_params,
      pretrainedImagenet: m.pretrained_imagenet ?? null,
      trainedOn: m.trained_on ?? null,
      metrics: m.metrics_test ?? {},
      lowConfidenceThreshold: m.low_confidence_threshold,
      input: {
        width: this.width,
        height: this.height,
        mean: m.input.mean,
        std: m.input.std,
      },
      classes: this.classes.map((c) => ({
        index: c.index,
        name: c.id,
        healthy: c.healthy,
        testF1: c.test_f1 ?? null,
      })),
    };
  }
}

/**
 * Control-view images: the photo with the background replaced (as the model sees it, but at
 * display resolution) and the mask itself.
 */
async function controlImages(
  image: Buffer,
  applyWith: Mask | null,
  mask: Mask,
  fillColor: [number, number, number],
): Promise<{ cutout: string; mask: string }> {
  const photo = await toRgb(
    sharp(image).rotate().removeAlpha().resize(PREVIEW_SIZE, PREVIEW_SIZE, { fit: 'inside', withoutEnlargement: true }),
  );
  const cut = applyWith ? await applyMask(photo.data, photo.width, photo.height, applyWith, fillColor) : photo.data;
  const cutoutJpeg = await sharp(cut, { raw: { width: photo.width, height: photo.height, channels: 3 } })
    .jpeg({ quality: 88 })
    .toBuffer();
  const maskPng = await sharp(mask.data, { raw: { width: mask.width, height: mask.height, channels: 1 } })
    .png()
    .toBuffer();
  return {
    cutout: `data:image/jpeg;base64,${cutoutJpeg.toString('base64')}`,
    mask: `data:image/png;base64,${maskPng.toString('base64')}`,
  };
}

/** Average color of the background pixels (mask < 10%); null when there are almost none. */
function meanBackgroundColor(rgb: Uint8Array, mask: Uint8Array): [number, number, number] | null {
  const sum = [0, 0, 0];
  let n = 0;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i]! < 26) {
      for (let c = 0; c < 3; c++) sum[c]! += rgb[i * 3 + c]!;
      n++;
    }
  }
  if (n < 0.01 * mask.length) return null;
  return [Math.round(sum[0]! / n), Math.round(sum[1]! / n), Math.round(sum[2]! / n)];
}

/** Clip negative values to 0 and divide by the maximum → range 0–1. */
export function normalizeCam(cam: number[][]): number[][] {
  let max = 0;
  for (const row of cam) for (const v of row) if (v > max) max = v;
  return cam.map((row) => row.map((v) => (max > 0 ? Math.max(0, v) / max : 0)));
}

function round(ms: number): number {
  return Math.round(ms * 10) / 10;
}

function validateMeta(meta: ModelMeta): void {
  const problems: string[] = [];
  if (!Array.isArray(meta.classes) || meta.classes.length === 0) problems.push('missing classes list');
  if (!meta.input || meta.input.mean?.length !== 3 || meta.input.std?.length !== 3) problems.push('input.mean/std must have 3 values');
  if (typeof meta.low_confidence_threshold !== 'number') problems.push('missing low_confidence_threshold');
  if (problems.length) throw new Error(`Invalid model_meta.json: ${problems.join('; ')}`);
}
