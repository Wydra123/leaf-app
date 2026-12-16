/**
 * Model correctness test, as required by model/README.md:
 * - 224×224 images (exact_check): probs ±1e-4, cam_top1 ±1e-3 (checks normalization and channel order),
 * - other images (e.g. 256×256, need resizing): same top-1 class only.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { before, describe, it } from 'node:test';
import { LeafModel, normalizeCam } from '../src/model.js';
import { MODEL_DIR } from '../src/paths.js';

const PROBS_TOL = 1e-4;
const CAM_TOL = 1e-3;

interface ExpectedSample {
  size: [number, number];
  exact_check: boolean;
  top1_index: number;
  top1_class: string;
  top1_prob: number;
  probs: number[];
  cam_top1: number[][];
}

const expected = JSON.parse(
  await fs.readFile(path.join(MODEL_DIR, 'samples_expected.json'), 'utf8'),
) as Record<string, ExpectedSample>;

function maxAbsDiff(a: number[], b: number[]): number {
  assert.equal(a.length, b.length, 'vectors have different lengths');
  return a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i]!)), 0);
}

describe(`model from ${MODEL_DIR} vs samples_expected.json`, () => {
  let model: LeafModel;

  before(async () => {
    model = await LeafModel.load(MODEL_DIR);
  });

  it('samples_expected.json contains test cases', () => {
    assert.ok(Object.keys(expected).length > 0);
  });

  for (const [file, exp] of Object.entries(expected)) {
    const mode = exp.exact_check ? `probs ±${PROBS_TOL}, cam ±${CAM_TOL}` : 'top-1 class only';
    it(`${file} (${exp.size.join('×')}, ${mode})`, async () => {
      const buf = await fs.readFile(path.join(MODEL_DIR, 'samples', file));
      const { tensor, width, height } = await model.preprocess(buf);
      assert.deepEqual([width, height], exp.size, 'image size does not match samples_expected.json');

      const out = await model.run(tensor);
      assert.equal(out.top1Index, exp.top1_index, `top-1: ${out.top1Index}, expected ${exp.top1_index} (${exp.top1_class})`);

      if (exp.exact_check) {
        const dp = maxAbsDiff(out.probs, exp.probs);
        assert.ok(dp <= PROBS_TOL, `probs: max difference ${dp.toExponential(2)} > ${PROBS_TOL}`);

        const dc = maxAbsDiff(out.camRaw.flat(), exp.cam_top1.flat());
        assert.ok(dc <= CAM_TOL, `cam_top1: max difference ${dc.toExponential(2)} > ${CAM_TOL}`);
      }
    });
  }

  it('predict() without background removal: top-3 with dataset class names, uncertainty flag and CAM normalized to 0–1', async () => {
    const [file, exp] = Object.entries(expected).find(([, e]) => e.exact_check)!;
    const buf = await fs.readFile(path.join(MODEL_DIR, 'samples', file));
    const p = await model.predict(buf, { removeBackground: false });

    assert.equal(p.top3.length, 3);
    assert.equal(p.top1.index, exp.top1_index);
    assert.equal(p.top1.name, exp.top1_class);
    assert.equal(p.top3[0]!.index, exp.top1_index);
    assert.ok(p.top3[0]!.probability >= p.top3[1]!.probability && p.top3[1]!.probability >= p.top3[2]!.probability);
    assert.equal(p.uncertain, exp.top1_prob < model.meta.low_confidence_threshold);
    assert.equal(p.healthy, model.meta.classes.find((c) => c.index === exp.top1_index)!.healthy);
    assert.equal(p.cam.length, 7);
    assert.equal(p.cam[0]!.length, 7);
    const flat = p.cam.flat();
    assert.ok(flat.every((v) => v >= 0 && v <= 1));
    assert.equal(Math.max(...flat), 1);
    assert.ok(p.timeMs >= 0);
  });

  it('normalizeCam: clips negatives, divides by the maximum, handles an all-zero map', () => {
    assert.deepEqual(normalizeCam([[-1, 2], [4, 0]]), [[0, 0.5], [1, 0]]);
    assert.deepEqual(normalizeCam([[0, 0], [0, 0]]), [[0, 0], [0, 0]]);
  });
});
