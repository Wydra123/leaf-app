import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));

/** Project root (works both from server/src via tsx and from server/dist). */
export const PROJECT_ROOT = path.resolve(here, '..', '..');

/** Model directory: <project>/model by default, can be overridden with MODEL_DIR. */
export const MODEL_DIR = path.resolve(PROJECT_ROOT, process.env.MODEL_DIR ?? 'model');

/** ISNet weights for AI background removal (downloaded by `npm run setup:bg-model`); override with BG_MODEL_PATH. */
export const BG_MODEL_PATH = path.resolve(PROJECT_ROOT, process.env.BG_MODEL_PATH ?? 'bg-model/isnet-general-use.onnx');

/** Built frontend. */
export const CLIENT_DIST = path.join(PROJECT_ROOT, 'client', 'dist');
