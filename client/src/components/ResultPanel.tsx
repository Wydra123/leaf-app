import { formatPercent, plantOf } from '../api';
import type { PredictResponse } from '../types';

interface Props {
  result: PredictResponse | null;
  loading: boolean;
  error: string | null;
  hasFile: boolean;
}

export default function ResultPanel({ result, loading, error, hasFile }: Props) {
  if (loading) {
    return (
      <div className="result-state" aria-live="polite" aria-busy="true">
        <div className="spinner" aria-hidden />
        <p>Analyzing the image…</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="alert error" role="alert">
        <strong>The image could not be analyzed.</strong>
        <p>{error}</p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="result-state muted">
        <p>{hasFile ? 'No result.' : 'Upload a photo of a leaf to see the diagnosis.'}</p>
      </div>
    );
  }

  const { top1, top3, uncertain, healthy, threshold } = result;

  return (
    <div className="result" aria-live="polite">
      <div className={`verdict ${healthy ? 'healthy' : 'diseased'}${uncertain ? ' uncertain' : ''}`}>
        <span className="verdict-icon" aria-hidden>
          {healthy ? '✓' : '!'}
        </span>
        <div>
          <div className="verdict-plant">
            {plantOf(top1.name)} · {healthy ? 'Healthy leaf' : 'Disease detected'}
          </div>
          <div className="verdict-title">{top1.name}</div>
          <div className="verdict-conf">
            Model confidence: <strong>{formatPercent(top1.probability)}</strong>
          </div>
        </div>
      </div>

      {uncertain && (
        <div className="alert warning" role="status">
          <strong>Uncertain result.</strong> The highest probability ({formatPercent(top1.probability)}) is below the{' '}
          {formatPercent(threshold)} threshold. Try a photo of a single leaf on a plain background in good light, or
          treat this result as a rough indication only.
        </div>
      )}

      <h3 className="bars-title">Most likely classes</h3>
      <ol className="bars">
        {top3.map((c, i) => (
          <li key={c.index} className={i === 0 ? 'top' : ''}>
            <div className="bar-label">
              <span className="class-name">{c.name}</span>
              <span className="bar-value">{formatPercent(c.probability)}</span>
            </div>
            <div
              className="bar-track"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(c.probability * 100)}
              aria-label={c.name}
            >
              <div
                className={`bar-fill ${c.healthy ? 'healthy' : 'diseased'}`}
                style={{ width: `${Math.max(c.probability * 100, 0.5)}%` }}
              />
            </div>
          </li>
        ))}
      </ol>

      <p className="meta-line">
        Prediction time: <strong>{result.timeMs.toLocaleString('en-US')} ms</strong> (preprocessing{' '}
        {result.timing.preprocessMs.toLocaleString('en-US')} ms
        {result.background.requested && <>, background removal {result.timing.backgroundMs.toLocaleString('en-US')} ms</>}, model {result.timing.inferenceMs.toLocaleString('en-US')} ms)
        · image {result.image.width}×{result.image.height} px
      </p>
    </div>
  );
}
