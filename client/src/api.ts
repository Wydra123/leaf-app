import type { BackgroundOptions, BackgroundSettings, ModelInfo, PredictResponse } from './types';

export const MAX_FILE_SIZE = 10 * 1024 * 1024;
export const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
export const ACCEPT_ATTR = '.jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp';

async function readError(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { error?: string };
    if (body.error) return body.error;
  } catch {
    /* response is not JSON */
  }
  if (res.status === 413) return 'The file is too large. The maximum image size is 10 MB.';
  if (res.status >= 500) return 'The server is not responding correctly. Is the backend running?';
  return `Server error (HTTP ${res.status}).`;
}

export async function predict(file: File, settings: BackgroundSettings, signal?: AbortSignal): Promise<PredictResponse> {
  const fd = new FormData();
  fd.append('image', file, file.name);
  fd.append('removeBackground', String(settings.removeBackground));
  fd.append('bgFill', settings.fill);
  fd.append('bgMethod', settings.method);
  let res: Response;
  try {
    res = await fetch('/api/predict', { method: 'POST', body: fd, signal });
  } catch (err) {
    if ((err as Error).name === 'AbortError') throw err;
    throw new Error('Cannot connect to the server. Check that the backend is running.');
  }
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as PredictResponse;
}

export async function fetchModelInfo(signal?: AbortSignal): Promise<ModelInfo> {
  const res = await fetch('/api/model', { signal });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as ModelInfo;
}

export async function fetchBackgroundOptions(signal?: AbortSignal): Promise<BackgroundOptions> {
  const res = await fetch('/api/background-options', { signal });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as BackgroundOptions;
}

/** Client-side validation (the server checks again anyway). */
export function validateFile(file: File): string | null {
  const ext = file.name.toLowerCase().split('.').pop() ?? '';
  const typeOk = ACCEPTED_TYPES.includes(file.type) || (!file.type && ['jpg', 'jpeg', 'png', 'webp'].includes(ext));
  if (!typeOk) return `Unsupported file format: "${file.name}". Allowed formats: JPG, PNG, WEBP.`;
  if (file.size > MAX_FILE_SIZE) {
    return `The file is too large (${(file.size / 1024 / 1024).toFixed(1)} MB). The maximum image size is 10 MB.`;
  }
  return null;
}

const pct = new Intl.NumberFormat('en-US', { style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1 });
export const formatPercent = (v: number) => pct.format(v);

/** Plant from a dataset class name: "Tomato_Late_blight" → "Tomato", "Pepper__bell___healthy" → "Pepper". */
export function plantOf(className: string): string {
  return className.split('_')[0] ?? className;
}
