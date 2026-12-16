/** HTTP endpoint tests (server on a random port). */
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import sharp from 'sharp';
import { createApp, MAX_FILE_SIZE } from '../src/app.js';
import { AutoSegmenter, IsnetSegmenter } from '../src/background.js';
import { LeafModel } from '../src/model.js';
import { BG_MODEL_PATH, MODEL_DIR } from '../src/paths.js';

let server: Server;
let base: string;
let model: LeafModel;

before(async () => {
  model = await LeafModel.load(MODEL_DIR);
  server = createApp(model).listen(0);
  await new Promise<void>((r) => server.once('listening', () => r()));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

after(() => {
  server.close();
});

function form(data: Uint8Array, type: string, name: string): FormData {
  const fd = new FormData();
  fd.append('image', new Blob([new Uint8Array(data)], { type }), name);
  return fd;
}

describe('API: background removal options', () => {
  it('GET /api/background-options without ISNet: only the color-based method', async () => {
    const body = await json(await fetch(`${base}/api/background-options`));
    assert.equal(body.defaultMethod, 'color');
    assert.equal(body.defaultFill, 'plantvillage');
    assert.deepEqual(
      body.methods.map((m: { method: string; available: boolean }) => [m.method, m.available]),
      [['ai', false], ['color', true]],
    );
  });

  it('bgMethod=ai when ISNet is not installed → 400 with a hint', async () => {
    const buf = await fs.readFile(path.join(MODEL_DIR, 'samples', 'sample_leaf.png'));
    const fd = form(buf, 'image/png', 'leaf.png');
    fd.append('bgMethod', 'ai');
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: fd });
    assert.equal(res.status, 400);
    assert.match((await json(res)).error, /setup:bg-model/);
  });

  it('invalid bgMethod → 400', async () => {
    const buf = await fs.readFile(path.join(MODEL_DIR, 'samples', 'sample_leaf.png'));
    const fd = form(buf, 'image/png', 'leaf.png');
    fd.append('bgMethod', 'magic');
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: fd });
    assert.equal(res.status, 400);
  });

  it('with ISNet installed, AI is the default method', async (t) => {
    const isnet = await IsnetSegmenter.load(BG_MODEL_PATH);
    if (!isnet) return t.skip('ISNet weights not installed');
    const srv = createApp(model, { segmenters: { ai: new AutoSegmenter(isnet) } }).listen(0);
    await new Promise<void>((r) => srv.once('listening', () => r()));
    try {
      const url = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
      assert.equal((await json(await fetch(`${url}/api/background-options`))).defaultMethod, 'ai');
      const buf = await fs.readFile(path.join(MODEL_DIR, 'samples', 'sample_leaf.png'));
      const body = await json(await fetch(`${url}/api/predict`, { method: 'POST', body: form(buf, 'image/png', 'leaf.png') }));
      assert.equal(body.background.applied, true);
      assert.ok(['ai', 'color'].includes(body.background.method));
    } finally {
      srv.close();
    }
  });
});

describe('API', () => {
  it('GET /api/model returns information from model_meta.json', async () => {
    const res = await fetch(`${base}/api/model`);
    assert.equal(res.status, 200);
    const body = await json(res);
    assert.equal(body.name, model.meta.model_display_name);
    assert.equal(body.nParams, model.meta.n_params);
    assert.deepEqual(
      body.classes.map((c: { name: string }) => c.name),
      [...model.meta.classes].sort((a, b) => a.index - b.index).map((c) => c.id),
    );
    assert.ok(typeof body.metrics.accuracy === 'number');
  });

  it('POST /api/predict (PNG) returns top-3 with dataset class names, a 7×7 CAM and timing', async () => {
    const buf = await fs.readFile(path.join(MODEL_DIR, 'samples', 'sample_gradient.png'));
    const fd = form(buf, 'image/png', 'a.png');
    fd.append('removeBackground', 'false'); // contract result from samples_expected.json
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: fd });
    assert.equal(res.status, 200);
    const body = await json(res);
    assert.equal(body.top3.length, 3);
    assert.equal(body.top1.name, 'Potato___Late_blight');
    assert.equal(body.top3[0].name, 'Potato___Late_blight');
    assert.equal(typeof body.uncertain, 'boolean');
    assert.equal(typeof body.healthy, 'boolean');
    assert.equal(body.cam.length, 7);
    assert.equal(typeof body.timeMs, 'number');
  });

  it('POST /api/predict rotates the image by EXIF (JPEG with orientation 6)', async () => {
    const jpeg = await sharp({ create: { width: 300, height: 200, channels: 3, background: '#3a7d2c' } })
      .jpeg()
      .withMetadata({ orientation: 6 })
      .toBuffer();
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: form(jpeg, 'image/jpeg', 'p.jpg') });
    assert.equal(res.status, 200);
    const body = await json(res);
    assert.deepEqual(body.image, { width: 200, height: 300 });
  });

  it('POST /api/predict removes the background by default and returns the control view', async () => {
    const buf = await fs.readFile(path.join(MODEL_DIR, 'samples', 'sample_leaf.png'));
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: form(buf, 'image/png', 'leaf.png') });
    assert.equal(res.status, 200);
    const body = await json(res);
    assert.equal(body.background.requested, true);
    assert.equal(typeof body.background.applied, 'boolean');
    assert.match(body.background.cutout, /^data:image\/jpeg;base64,/);
    assert.match(body.background.mask, /^data:image\/png;base64,/);
  });

  it('removeBackground=false gives the contract result', async () => {
    const buf = await fs.readFile(path.join(MODEL_DIR, 'samples', 'sample_gradient.png'));
    const fd = form(buf, 'image/png', 'a.png');
    fd.append('removeBackground', 'false');
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: fd });
    const body = await json(res);
    assert.equal(body.background.requested, false);
    assert.ok(Math.abs(body.top1.probability - 0.9963405132293701) < 1e-4);
  });

  it('invalid bgFill → 400', async () => {
    const buf = await fs.readFile(path.join(MODEL_DIR, 'samples', 'sample_gradient.png'));
    const fd = form(buf, 'image/png', 'a.png');
    fd.append('bgFill', 'purple');
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: fd });
    assert.equal(res.status, 400);
    assert.match((await json(res)).error, /bgFill/);
  });

  it('WEBP is accepted', async () => {
    const webp = await sharp({ create: { width: 64, height: 64, channels: 4, background: '#00ff0080' } }).webp().toBuffer();
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: form(webp, 'image/webp', 'x.webp') });
    assert.equal(res.status, 200);
  });

  it('no file → 400 with a readable message', async () => {
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: new FormData() });
    assert.equal(res.status, 400);
    assert.match((await json(res)).error, /No image was uploaded/);
  });

  it('wrong format (GIF) → 415', async () => {
    const gif = await sharp({ create: { width: 8, height: 8, channels: 3, background: '#fff' } }).gif().toBuffer();
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: form(gif, 'image/gif', 'x.gif') });
    assert.equal(res.status, 415);
    assert.match((await json(res)).error, /Unsupported file format/);
  });

  it('file pretending to be a PNG (text) → 400', async () => {
    const res = await fetch(`${base}/api/predict`, {
      method: 'POST',
      body: form(new TextEncoder().encode('this is not an image'), 'image/png', 'fake.png'),
    });
    assert.equal(res.status, 400);
    assert.match((await json(res)).error, /could not be read as an image/);
  });

  it('file > 10 MB → 413', async () => {
    const big = new Uint8Array(MAX_FILE_SIZE + 1024);
    const res = await fetch(`${base}/api/predict`, { method: 'POST', body: form(big, 'image/jpeg', 'big.jpg') });
    assert.equal(res.status, 413);
    assert.match((await json(res)).error, /too large/);
  });

  it('unknown API endpoint → 404 JSON', async () => {
    const res = await fetch(`${base}/api/does-not-exist`);
    assert.equal(res.status, 404);
    assert.ok((await json(res)).error);
  });
});

async function json(res: Response): Promise<any> {
  return res.json();
}
