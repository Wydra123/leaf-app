import { useState } from 'react';
import { formatPercent } from '../api';
import type { BackgroundFill, BackgroundOptions, BackgroundSettings, PredictResponse, SegmentationMethod } from '../types';

interface Props {
  result: PredictResponse | null;
  loading: boolean;
  hasFile: boolean;
  settings: BackgroundSettings;
  options: BackgroundOptions | null;
  onSettingsChange: (settings: BackgroundSettings) => void;
}

const FILL_LABELS: Record<BackgroundFill, string> = {
  plantvillage: 'PlantVillage gray (like the training photos)',
  own: "This photo's average background color",
  neutral: 'Neutral (normalization mean)',
  black: 'Black',
  white: 'White',
};

const METHOD_LABELS: Record<SegmentationMethod, string> = {
  ai: 'AI (ISNet neural network)',
  color: 'Color-based (classic, fast)',
};

type View = 'cutout' | 'mask';

/** Control view: shows how the background was removed and what the model actually received. */
export default function BackgroundView({ result, loading, hasFile, settings, options, onSettingsChange }: Props) {
  const [view, setView] = useState<View>('cutout');
  const bg = result?.background;
  const aiAvailable = options?.methods.find((m) => m.method === 'ai')?.available ?? true;
  const off = !settings.removeBackground;

  return (
    <div className="bgview">
      <div className="bg-settings">
        <label className="toggle">
          <input
            type="checkbox"
            checked={settings.removeBackground}
            disabled={loading}
            onChange={(e) => onSettingsChange({ ...settings, removeBackground: e.target.checked })}
          />
          <span>Remove background before prediction</span>
        </label>
        <label className={`select${off ? ' disabled' : ''}`}>
          <span>Method</span>
          <select
            value={settings.method}
            disabled={loading || off}
            onChange={(e) => onSettingsChange({ ...settings, method: e.target.value as SegmentationMethod })}
          >
            <option value="ai" disabled={!aiAvailable}>
              {METHOD_LABELS.ai}
              {aiAvailable ? '' : ' (not installed)'}
            </option>
            <option value="color">{METHOD_LABELS.color}</option>
          </select>
        </label>
        <label className={`select${off ? ' disabled' : ''}`}>
          <span>Fill</span>
          <select
            value={settings.fill}
            disabled={loading || off}
            onChange={(e) => onSettingsChange({ ...settings, fill: e.target.value as BackgroundFill })}
          >
            {(options?.fills ?? (Object.keys(FILL_LABELS) as BackgroundFill[])).map((f) => (
              <option key={f} value={f}>
                {FILL_LABELS[f]}
              </option>
            ))}
          </select>
        </label>
        {!aiAvailable && (
          <p className="bg-note">
            AI background removal is not installed on the server. Run <code>npm run setup:bg-model</code> and restart it.
          </p>
        )}
      </div>

      {loading ? (
        <div className="bg-frame">
          <div className="result-state">
            <div className="spinner" aria-hidden />
            <p>Removing the background…</p>
            {settings.removeBackground && settings.method === 'ai' && <p className="bg-note">The AI method takes 1–2 s.</p>}
          </div>
        </div>
      ) : !bg ? (
        <div className="bg-frame">
          <div className="result-state muted">
            <p>{hasFile ? 'No result.' : 'Upload a photo to see how its background is removed.'}</p>
          </div>
        </div>
      ) : !bg.requested ? (
        <div className="bg-frame">
          <div className="result-state muted">
            <p>Background removal is off: the model receives the original photo.</p>
          </div>
        </div>
      ) : (
        <>
          <div className="tabs" role="tablist" aria-label="Control view">
            <button type="button" role="tab" aria-selected={view === 'cutout'} className={view === 'cutout' ? 'active' : ''} onClick={() => setView('cutout')}>
              Model input
            </button>
            <button type="button" role="tab" aria-selected={view === 'mask'} className={view === 'mask' ? 'active' : ''} onClick={() => setView('mask')}>
              Mask
            </button>
          </div>
          <div className="bg-frame">
            {view === 'cutout' && bg.cutout && (
              <img className="preview" src={bg.cutout} alt="Photo with the background removed, as the model sees it" />
            )}
            {view === 'mask' && bg.mask && (
              <img className="preview mask" src={bg.mask} alt="Segmentation mask: white is the leaf, black is the background" />
            )}
          </div>

          {bg.applied ? (
            <p className="bg-stats">
              {bg.methodLabel} · leaf area <strong>{formatPercent(bg.foregroundRatio ?? 0)}</strong> · fill{' '}
              <span className="swatch" style={{ background: `rgb(${bg.fillColor.join(',')})` }} title={`rgb(${bg.fillColor.join(', ')})`} /> ·{' '}
              {result.timing.backgroundMs.toLocaleString('en-US')} ms
            </p>
          ) : (
            <div className="alert warning" role="status">
              <strong>Background not removed.</strong> {bg.reason} The model received the original photo.
            </div>
          )}
          {bg.note && (
            <div className="alert info" role="status">
              <strong>Fallback.</strong> {bg.note}
            </div>
          )}
          <p className="bg-note">
            {view === 'cutout'
              ? 'This is the image passed to the model (before resizing to 224×224). The photo and the Grad-CAM view show the original.'
              : 'White = leaf, black = background. Pale spots inside the leaf are kept as part of the leaf.'}
          </p>
        </>
      )}
    </div>
  );
}
