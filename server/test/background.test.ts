/** Background removal tests on synthetic "leaf" images where the true mask is known. */
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { before, describe, it } from 'node:test';
import sharp from 'sharp';
import {
  applyMask,
  AutoSegmenter,
  IsnetSegmenter,
  resizeMask,
  segmentLeaf,
  segmentRgb,
  type Segmenter,
} from '../src/background.js';
import { LeafModel, PLANTVILLAGE_BACKGROUND } from '../src/model.js';
import { BG_MODEL_PATH, MODEL_DIR } from '../src/paths.js';

const W = 320;
const H = 240;
type RGB = [number, number, number];

/** Deterministic pseudo-random noise. */
function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32 - 0.5) * 2;
}

interface Scene {
  rgb: Uint8Array;
  truth: Uint8Array;
}

/**
 * Plain background with a slight lighting gradient and noise, an elliptical green leaf with brown
 * spots and one pale lesion that has exactly the background color (must be kept by hole filling).
 */
function leafScene(opts: { cx?: number; cy?: number; rx?: number; ry?: number; bg?: RGB } = {}): Scene {
  const { cx = 160, cy = 120, rx = 100, ry = 70, bg = [196, 192, 184] } = opts;
  const noise = rng(42);
  const rgb = new Uint8Array(W * H * 3);
  const truth = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const inLeaf = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1;
      const shade = (x / W) * 14 - 7; // lighting gradient across the background
      let c: RGB = [bg[0] + shade, bg[1] + shade, bg[2] + shade];
      if (inLeaf) {
        truth[i] = 1;
        c = [72, 128, 48];
        if ((x - cx - 30) ** 2 + (y - cy + 15) ** 2 < 12 ** 2) c = [128, 88, 46]; // brown spot
        if ((x - cx + 35) ** 2 + (y - cy - 10) ** 2 < 14 ** 2) c = [bg[0], bg[1], bg[2]]; // pale lesion = bg color
      }
      for (let k = 0; k < 3; k++) rgb[i * 3 + k] = Math.max(0, Math.min(255, Math.round(c[k]! + noise() * 4)));
    }
  }
  return { rgb, truth };
}

function iou(mask: Uint8Array, truth: Uint8Array): number {
  let inter = 0;
  let union = 0;
  for (let i = 0; i < truth.length; i++) {
    const a = mask[i]! > 127 ? 1 : 0;
    const b = truth[i]!;
    inter += a & b;
    union += a | b;
  }
  return inter / union;
}

describe('background removal', () => {
  it('separates a leaf from a plain background (IoU > 0.95), keeping pale lesions inside the leaf', () => {
    const { rgb, truth } = leafScene();
    const seg = segmentRgb(rgb, W, H);
    assert.equal(seg.applied, true);
    const score = iou(seg.mask.data, truth);
    assert.ok(score > 0.95, `IoU ${score.toFixed(3)}`);
    // Centre of the pale lesion (same color as the background) must stay part of the leaf.
    assert.equal(seg.mask.data[(120 + 10) * W + (160 - 35)], 255);
  });

  it('works when the leaf touches the image edge', () => {
    const { rgb, truth } = leafScene({ cx: 250, rx: 110 });
    const seg = segmentRgb(rgb, W, H);
    assert.equal(seg.applied, true);
    const score = iou(seg.mask.data, truth);
    assert.ok(score > 0.93, `IoU ${score.toFixed(3)}`);
  });

  it('works on a dark background', () => {
    const { rgb, truth } = leafScene({ bg: [38, 36, 40] });
    const seg = segmentRgb(rgb, W, H);
    assert.equal(seg.applied, true);
    assert.ok(iou(seg.mask.data, truth) > 0.95);
  });

  it('is not applied to an image without a leaf (uniform background)', () => {
    const noise = rng(7);
    const rgb = new Uint8Array(W * H * 3).map(() => 180 + Math.round(noise() * 3));
    const seg = segmentRgb(rgb, W, H);
    assert.equal(seg.applied, false);
    assert.ok(seg.reason);
  });

  it('applyMask keeps leaf pixels and replaces the background with the fill color', async () => {
    const { rgb, truth } = leafScene();
    const seg = segmentRgb(rgb, W, H);
    const out = await applyMask(rgb, W, H, seg.mask, [1, 2, 3]);
    const leaf = 120 * W + 160; // leaf centre
    const bg = 5 * W + 5; // corner
    assert.deepEqual([...out.subarray(leaf * 3, leaf * 3 + 3)], [...rgb.subarray(leaf * 3, leaf * 3 + 3)]);
    assert.deepEqual([...out.subarray(bg * 3, bg * 3 + 3)], [1, 2, 3]);
    assert.equal(truth[leaf], 1);
  });

  it('applyMask with a mask of a different size (resized) lines up with the image', async () => {
    const { rgb, truth } = leafScene();
    const seg = segmentRgb(rgb, W, H);
    // Image at half resolution: the mask must be resized to 160×120 and still match the leaf.
    const small = await sharp(rgb, { raw: { width: W, height: H, channels: 3 } })
      .resize(W / 2, H / 2, { fit: 'fill' })
      .raw()
      .toBuffer();
    const out = await applyMask(small, W / 2, H / 2, seg.mask, [1, 2, 3]);
    let wrong = 0;
    for (let y = 0; y < H / 2; y++) {
      for (let x = 0; x < W / 2; x++) {
        const i = y * (W / 2) + x;
        const isFill = out[i * 3] === 1 && out[i * 3 + 1] === 2 && out[i * 3 + 2] === 3;
        if (isFill === !!truth[2 * y * W + 2 * x]) wrong++;
      }
    }
    assert.ok(wrong / ((W / 2) * (H / 2)) < 0.05, `${wrong} misplaced pixels`);
  });

  it('segmentLeaf works on an encoded JPEG with EXIF rotation', async () => {
    const { rgb } = leafScene();
    const jpeg = await sharp(rgb, { raw: { width: W, height: H, channels: 3 } })
      .jpeg({ quality: 92 })
      .withMetadata({ orientation: 6 })
      .toBuffer();
    const seg = await segmentLeaf(jpeg);
    assert.equal(seg.applied, true);
    // Rotated by 90°: the working copy is portrait.
    assert.ok(seg.mask.height > seg.mask.width);
    assert.ok(seg.foregroundRatio > 0.25 && seg.foregroundRatio < 0.45, `ratio ${seg.foregroundRatio}`);
  });
});

describe('predict() with background removal', () => {
  let model: LeafModel;
  let leafPng: Buffer;

  before(async () => {
    model = await LeafModel.load(MODEL_DIR);
    const { rgb } = leafScene();
    leafPng = await sharp(rgb, { raw: { width: W, height: H, channels: 3 } }).png().toBuffer();
  });

  it('removeBackground: false gives exactly the contract result (samples_expected.json)', async () => {
    const expected = JSON.parse(await fs.readFile(path.join(MODEL_DIR, 'samples_expected.json'), 'utf8'));
    const exp = expected['sample_gradient.png'];
    const buf = await fs.readFile(path.join(MODEL_DIR, 'samples', 'sample_gradient.png'));
    const p = await model.predict(buf, { removeBackground: false });
    assert.equal(p.top1.index, exp.top1_index);
    assert.ok(Math.abs(p.top1.probability - exp.top1_prob) < 1e-4);
    assert.equal(p.background.requested, false);
    assert.equal(p.background.cutout, null);
  });

  it('returns control-view images and the leaf area when the background is removed', async () => {
    const p = await model.predict(leafPng);
    const bg = p.background;
    assert.equal(bg.requested, true);
    assert.equal(bg.applied, true);
    assert.equal(bg.fill, 'plantvillage');
    assert.deepEqual(bg.fillColor, PLANTVILLAGE_BACKGROUND);
    assert.equal(bg.method, 'color');
    assert.match(bg.cutout!, /^data:image\/jpeg;base64,/);
    assert.match(bg.mask!, /^data:image\/png;base64,/);
    assert.ok(bg.foregroundRatio! > 0.25 && bg.foregroundRatio! < 0.45);
    assert.ok(p.timing.backgroundMs >= 0);
  });

  it('fill "own" uses the average color of the photo\'s own background', async () => {
    const p = await model.predict(leafPng, { fill: 'own' });
    const [r, g, b] = p.background.fillColor;
    // Scene background is (196, 192, 184) ± a lighting gradient of ±7.
    assert.ok(Math.abs(r - 196) <= 6 && Math.abs(g - 192) <= 6 && Math.abs(b - 184) <= 6, `got ${r},${g},${b}`);
  });

  it('fill "neutral" is the normalization mean (≈ 0 after normalization)', async () => {
    const p = await model.predict(leafPng, { fill: 'neutral' });
    assert.deepEqual(p.background.fillColor, [124, 116, 104]);
  });
});

describe('AutoSegmenter (AI with color-based fallback)', () => {
  const fake = (ratio: number, method: 'ai' | 'color'): Segmenter => ({
    method,
    label: method,
    segment: async () => ({ mask: { width: 1, height: 1, data: new Uint8Array([255]) }, applied: true, foregroundRatio: ratio }),
  });

  it('uses the AI mask normally (also when it is somewhat smaller: shadows are not leaf)', async () => {
    const seg = await new AutoSegmenter(fake(0.3, 'ai'), fake(0.4, 'color')).segment(Buffer.alloc(0));
    assert.equal(seg.methodUsed, 'ai');
    assert.equal(seg.note, undefined);
  });

  it('falls back to the color-based mask when the AI found less than half of the leaf', async () => {
    const seg = await new AutoSegmenter(fake(0.1, 'ai'), fake(0.5, 'color')).segment(Buffer.alloc(0));
    assert.equal(seg.methodUsed, 'color');
    assert.equal(seg.foregroundRatio, 0.5);
    assert.match(seg.note!, /color-based mask was used/);
  });
});

describe('ISNet segmenter', async () => {
  const isnet = await IsnetSegmenter.load(BG_MODEL_PATH);
  const skip = isnet ? false : `ISNet weights not installed (${BG_MODEL_PATH}); run "npm run setup:bg-model"`;

  it('segments a synthetic leaf (IoU > 0.9) and keeps the pale lesion', { skip }, async () => {
    const { rgb, truth } = leafScene();
    const png = await sharp(rgb, { raw: { width: W, height: H, channels: 3 } }).png().toBuffer();
    const seg = await isnet!.segment(png);
    assert.equal(seg.applied, true);
    const mask = await resizeMask(seg.mask, W, H);
    const score = iou(mask, truth);
    assert.ok(score > 0.9, `IoU ${score.toFixed(3)}`);
    assert.ok(mask[(120 + 10) * W + (160 - 35)]! > 127);
  });

  it('keeps the photo aspect ratio and applies EXIF rotation', { skip }, async () => {
    const { rgb } = leafScene();
    const jpeg = await sharp(rgb, { raw: { width: W, height: H, channels: 3 } }).jpeg().withMetadata({ orientation: 6 }).toBuffer();
    const seg = await isnet!.segment(jpeg);
    assert.equal(seg.mask.width * W, seg.mask.height * H); // rotated: 240×320 → portrait
  });
});
