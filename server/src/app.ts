import fs from 'node:fs';
import path from 'node:path';
import express, { type ErrorRequestHandler, type Request, type Response } from 'express';
import multer from 'multer';
import sharp from 'sharp';
import { colorSegmenter, type SegmentationMethod, type Segmenter } from './background.js';
import { BACKGROUND_FILLS, type BackgroundFill, type LeafModel } from './model.js';

export const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB
const ALLOWED_MIME = new Set(['image/jpeg', 'image/jpg', 'image/pjpeg', 'image/png', 'image/webp']);
const ALLOWED_FORMATS = new Set(['jpeg', 'png', 'webp']);
const FORMAT_HINT = 'Allowed formats: JPG, PNG, WEBP.';

/** Error with an HTTP status and a readable message, returned to the client as { error }. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly code: string,
  ) {
    super(message);
  }
}

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_FILE_SIZE, files: 1 },
  fileFilter: (_req, file, cb) => {
    if (ALLOWED_MIME.has(file.mimetype.toLowerCase())) cb(null, true);
    else cb(new ApiError(415, `Unsupported file format (${file.mimetype || 'unknown'}). ${FORMAT_HINT}`, 'UNSUPPORTED_FORMAT'));
  },
});

export interface AppOptions {
  /** Directory with the built frontend (client/dist), served in production mode. */
  staticDir?: string | null;
  /** Extra segmenters, e.g. { ai: AutoSegmenter } when the ISNet weights are installed. */
  segmenters?: Partial<Record<SegmentationMethod, Segmenter>>;
}

export function createApp(model: LeafModel, options: AppOptions = {}) {
  const app = express();
  app.disable('x-powered-by');

  app.get('/api/model', (_req, res) => {
    res.json(model.info());
  });

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', model: model.meta.model });
  });

  // Background removal: which segmentation methods are available, and the defaults.
  const segmenters: Partial<Record<SegmentationMethod, Segmenter>> = { color: colorSegmenter, ...options.segmenters };
  const defaultMethod: SegmentationMethod = segmenters.ai ? 'ai' : 'color';

  app.get('/api/background-options', (_req, res) => {
    res.json({
      methods: (['ai', 'color'] as const).map((m) => ({
        method: m,
        label: m === 'ai' ? 'AI (ISNet)' : colorSegmenter.label,
        available: !!segmenters[m],
      })),
      defaultMethod,
      fills: BACKGROUND_FILLS,
      defaultFill: 'plantvillage',
    });
  });

  app.post('/api/predict', upload.single('image'), async (req: Request, res: Response) => {
    const file = req.file;
    if (!file) {
      throw new ApiError(400, 'No image was uploaded. Send the file in the "image" form field.', 'NO_FILE');
    }

    // The MIME type comes from the browser, so check the actual file content as well.
    let format: string | undefined;
    try {
      format = (await sharp(file.buffer).metadata()).format;
    } catch {
      throw new ApiError(400, `The file could not be read as an image: it is corrupted or not a picture. ${FORMAT_HINT}`, 'INVALID_IMAGE');
    }
    if (!format || !ALLOWED_FORMATS.has(format)) {
      throw new ApiError(415, `Unsupported image format (${format ?? 'unknown'}). ${FORMAT_HINT}`, 'UNSUPPORTED_FORMAT');
    }

    // Optional form fields: removeBackground ("true"/"false", default true), bgFill, bgMethod (ai|color).
    const body = (req.body ?? {}) as Record<string, unknown>;
    const removeBackground = parseBool(body.removeBackground, true);
    if (removeBackground === null) {
      throw new ApiError(400, 'Invalid "removeBackground" value. Use "true" or "false".', 'INVALID_OPTION');
    }
    const fill = body.bgFill ?? 'plantvillage';
    if (typeof fill !== 'string' || !(BACKGROUND_FILLS as readonly string[]).includes(fill)) {
      throw new ApiError(400, `Invalid "bgFill" value. Use one of: ${BACKGROUND_FILLS.join(', ')}.`, 'INVALID_OPTION');
    }
    const method = body.bgMethod ?? defaultMethod;
    if (method !== 'ai' && method !== 'color') {
      throw new ApiError(400, 'Invalid "bgMethod" value. Use "ai" or "color".', 'INVALID_OPTION');
    }
    const segmenter = segmenters[method];
    if (!segmenter) {
      throw new ApiError(
        400,
        'AI background removal is not available on this server (model file missing: run "npm run setup:bg-model"). Use the color-based method.',
        'METHOD_UNAVAILABLE',
      );
    }

    try {
      const prediction = await model.predict(file.buffer, { removeBackground, fill: fill as BackgroundFill, segmenter });
      res.json({ ...prediction, fileName: file.originalname, model: model.meta.model_display_name });
    } catch (err) {
      console.error('[predict] processing error:', err);
      throw new ApiError(422, 'The image could not be processed. Please try a different file.', 'PROCESSING_FAILED');
    }
  });

  app.use('/api', (_req, _res, next) => {
    next(new ApiError(404, 'API endpoint not found.', 'NOT_FOUND'));
  });

  // Production: Express serves the built frontend (SPA).
  const staticDir = options.staticDir;
  if (staticDir && fs.existsSync(path.join(staticDir, 'index.html'))) {
    app.use(express.static(staticDir, { index: 'index.html', maxAge: '1h' }));
    app.use((req, res, next) => {
      if (req.method !== 'GET' && req.method !== 'HEAD') return next();
      res.sendFile(path.join(staticDir, 'index.html'));
    });
  }

  app.use(errorHandler);
  return app;
}

/** "true"/"1"/"on" → true, "false"/"0"/"off" → false, missing → fallback, anything else → null. */
function parseBool(value: unknown, fallback: boolean): boolean | null {
  if (value === undefined || value === '') return fallback;
  const v = String(value).toLowerCase();
  if (['true', '1', 'on', 'yes'].includes(v)) return true;
  if (['false', '0', 'off', 'no'].includes(v)) return false;
  return null;
}

const errorHandler: ErrorRequestHandler = (err, _req, res, _next) => {
  if (err instanceof ApiError) {
    res.status(err.status).json({ error: err.message, code: err.code });
    return;
  }
  if (err instanceof multer.MulterError) {
    const mb = Math.round(MAX_FILE_SIZE / 1024 / 1024);
    const map: Partial<Record<multer.ErrorCode, [number, string]>> = {
      LIMIT_FILE_SIZE: [413, `The file is too large. The maximum image size is ${mb} MB.`],
      LIMIT_FILE_COUNT: [400, 'Only one image can be uploaded at a time.'],
      LIMIT_UNEXPECTED_FILE: [400, 'Unexpected file field. Send the image in the "image" field.'],
    };
    const [status, message] = map[err.code] ?? [400, `File upload error (${err.code}).`];
    res.status(status).json({ error: message, code: err.code });
    return;
  }
  console.error('[server] unexpected error:', err);
  res.status(500).json({ error: 'Internal server error. Please try again later.', code: 'INTERNAL' });
};
