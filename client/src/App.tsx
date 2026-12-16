import { useCallback, useEffect, useRef, useState } from 'react';
import { fetchBackgroundOptions, fetchModelInfo, predict } from './api';
import BackgroundView from './components/BackgroundView';
import GradCamView from './components/GradCamView';
import ResultPanel from './components/ResultPanel';
import UploadZone from './components/UploadZone';
import type { BackgroundOptions, BackgroundSettings, ModelInfo, PredictResponse } from './types';

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [bgSettings, setBgSettings] = useState<BackgroundSettings>({
    removeBackground: true,
    method: 'ai',
    fill: 'plantvillage',
  });
  const [bgOptions, setBgOptions] = useState<BackgroundOptions | null>(null);

  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);

  const requestRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    // Model info only feeds the header badge; on failure the badge is simply hidden.
    fetchModelInfo(ctrl.signal)
      .then(setModelInfo)
      .catch(() => {
        /* no badge */
      });
    // Server defaults for background removal (AI only when the ISNet weights are installed).
    fetchBackgroundOptions(ctrl.signal)
      .then((opts) => {
        setBgOptions(opts);
        setBgSettings((s) => ({ ...s, method: opts.defaultMethod, fill: opts.defaultFill }));
      })
      .catch(() => {
        /* keep the built-in defaults */
      });
    return () => ctrl.abort();
  }, []);

  // Release the preview URL when the image changes.
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const analyze = useCallback(async (f: File, settings: BackgroundSettings) => {
    requestRef.current?.abort();
    const ctrl = new AbortController();
    requestRef.current = ctrl;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await predict(f, settings, ctrl.signal);
      if (!ctrl.signal.aborted) setResult(res);
    } catch (err) {
      if ((err as Error).name !== 'AbortError') setError((err as Error).message);
    } finally {
      if (requestRef.current === ctrl) setLoading(false);
    }
  }, []);

  const onFile = useCallback(
    (f: File) => {
      setFile(f);
      setPreviewUrl(URL.createObjectURL(f));
      void analyze(f, bgSettings);
    },
    [analyze, bgSettings],
  );

  // Changing the background settings re-runs the analysis of the current photo.
  const onSettingsChange = useCallback(
    (settings: BackgroundSettings) => {
      setBgSettings(settings);
      if (file) void analyze(file, settings);
    },
    [analyze, file],
  );

  const onInvalid = useCallback((message: string) => {
    requestRef.current?.abort();
    setLoading(false);
    setResult(null);
    setError(message);
  }, []);

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <span className="brand-icon" aria-hidden>
            🍃
          </span>
          <div>
            <h1>Leaf Disease Recognition</h1>
            <p className="subtitle">Pepper, potato and tomato: leaf photo classification with a Grad-CAM explanation</p>
          </div>
        </div>
        {modelInfo && <span className="model-badge">Model: {modelInfo.model}</span>}
      </header>

      <main>
        <section className="grid-top">
          <div className="card">
            <h2>1. Leaf photo</h2>
            <UploadZone file={file} previewUrl={previewUrl} disabled={loading} onFile={onFile} onInvalid={onInvalid} />
          </div>
          <div className="card">
            <h2>2. Background removal <span className="h2-note">(control view)</span></h2>
            <BackgroundView
              result={result}
              loading={loading}
              hasFile={!!file}
              settings={bgSettings}
              options={bgOptions}
              onSettingsChange={onSettingsChange}
            />
          </div>
          <div className="card">
            <h2>3. Result</h2>
            <ResultPanel result={result} loading={loading} error={error} hasFile={!!file} />
          </div>
        </section>

        {result && previewUrl && (
          <section className="card">
            <h2>4. What did the model look at? (Grad-CAM)</h2>
            <GradCamView
              imageUrl={previewUrl}
              cam={result.cam}
              label={result.top1.name}
              backgroundRemoved={result.background.applied}
            />
          </section>
        )}
      </main>
    </div>
  );
}
