export interface ClassScore {
  index: number;
  /** Class name exactly as in the dataset, e.g. "Tomato_Late_blight". */
  name: string;
  healthy: boolean;
  probability: number;
}

export interface PredictResponse {
  top3: ClassScore[];
  top1: ClassScore;
  uncertain: boolean;
  healthy: boolean;
  threshold: number;
  /** CAM of the top-1 class (row-major), values 0–1. */
  cam: number[][];
  camSize: { height: number; width: number };
  timeMs: number;
  timing: { preprocessMs: number; backgroundMs: number; inferenceMs: number };
  image: { width: number; height: number };
  background: BackgroundInfo;
  fileName: string;
  model: string;
}

export type BackgroundFill = 'plantvillage' | 'own' | 'neutral' | 'black' | 'white';
export type SegmentationMethod = 'ai' | 'color';

export interface BackgroundSettings {
  removeBackground: boolean;
  method: SegmentationMethod;
  fill: BackgroundFill;
}

export interface BackgroundOptions {
  methods: { method: SegmentationMethod; label: string; available: boolean }[];
  defaultMethod: SegmentationMethod;
  fills: BackgroundFill[];
  defaultFill: BackgroundFill;
}

export interface BackgroundInfo {
  requested: boolean;
  applied: boolean;
  /** Why removal was not applied. */
  reason: string | null;
  /** Method actually used (after a possible fallback). */
  method: SegmentationMethod | null;
  methodLabel: string | null;
  /** E.g. why the color-based fallback was used. */
  note: string | null;
  fill: BackgroundFill;
  fillColor: [number, number, number];
  /** Leaf area as a fraction of the image. */
  foregroundRatio: number | null;
  /** The photo with the background removed, as the model sees it (data URL). */
  cutout: string | null;
  /** Segmentation mask, white = leaf (data URL). */
  mask: string | null;
}

export interface ModelClass {
  index: number;
  name: string;
  healthy: boolean;
  testF1: number | null;
}

export interface ModelInfo {
  model: string;
  name: string;
  nParams: number;
  pretrainedImagenet: boolean | null;
  trainedOn: string | null;
  metrics: Record<string, number>;
  lowConfidenceThreshold: number;
  input: { width: number; height: number; mean: number[]; std: number[] };
  classes: ModelClass[];
}
