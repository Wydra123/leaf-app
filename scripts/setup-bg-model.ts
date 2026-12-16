/**
 * Downloads the ISNet weights (isnet-general-use, ~170 MB) used for AI background removal
 * into bg-model/ and verifies the SHA-256 checksum. Run with: npm run setup:bg-model
 *
 * Source: the rembg project's model release (ISNet / DIS, https://github.com/xuebinqin/DIS).
 */
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const URL = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx';
const SHA256 = '60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const target = path.resolve(root, process.env.BG_MODEL_PATH ?? 'bg-model/isnet-general-use.onnx');

function sha256(file: string): string {
  return createHash('sha256').update(fs.readFileSync(file)).digest('hex');
}

if (fs.existsSync(target) && sha256(target) === SHA256) {
  console.log(`ISNet weights already installed: ${target}`);
  process.exit(0);
}

console.log(`Downloading ${URL}\n  → ${target}`);
fs.mkdirSync(path.dirname(target), { recursive: true });
const res = await fetch(URL);
if (!res.ok || !res.body) {
  console.error(`Download failed: HTTP ${res.status}`);
  process.exit(1);
}
const total = Number(res.headers.get('content-length') ?? 0);
const chunks: Uint8Array[] = [];
let received = 0;
let lastPct = -1;
for await (const chunk of res.body as unknown as AsyncIterable<Uint8Array>) {
  chunks.push(chunk);
  received += chunk.length;
  const pct = total ? Math.floor((received / total) * 100) : -1;
  if (pct !== lastPct && pct % 10 === 0) {
    console.log(`  ${pct}% (${(received / 1e6).toFixed(0)} MB)`);
    lastPct = pct;
  }
}
const tmp = `${target}.part`;
fs.writeFileSync(tmp, Buffer.concat(chunks));
const hash = sha256(tmp);
if (hash !== SHA256) {
  fs.rmSync(tmp);
  console.error(`Checksum mismatch: expected ${SHA256}, got ${hash}. The file was not installed.`);
  process.exit(1);
}
fs.renameSync(tmp, target);
console.log('Done. Restart the server to enable AI background removal.');
