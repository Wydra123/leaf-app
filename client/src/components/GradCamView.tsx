import { useEffect, useMemo, useRef, useState } from 'react';
import { camToImageData, jetCssGradient } from '../cam';

interface Props {
  imageUrl: string;
  /** CAM map (row-major), values 0–1. */
  cam: number[][];
  label: string;
  /** The model received the image with the background removed. */
  backgroundRemoved?: boolean;
}

/** Maximum longer side of the canvas: large phone photos are drawn at this resolution. */
const MAX_CANVAS_SIDE = 1600;

export default function GradCamView({ imageUrl, cam, label, backgroundRemoved = false }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [opacity, setOpacity] = useState(0.5);
  const [showCam, setShowCam] = useState(true);

  // Load the image (the browser applies EXIF orientation, just like the server).
  useEffect(() => {
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (!cancelled) setImage(img);
    };
    img.src = imageUrl;
    return () => {
      cancelled = true;
    };
  }, [imageUrl]);

  // Heatmap: the h×w CAM upscaled bilinearly to the image (canvas) size.
  const heatmap = useMemo(() => {
    if (!image) return null;
    const scale = Math.min(1, MAX_CANVAS_SIDE / Math.max(image.naturalWidth, image.naturalHeight));
    const W = Math.max(1, Math.round(image.naturalWidth * scale));
    const H = Math.max(1, Math.round(image.naturalHeight * scale));
    const off = document.createElement('canvas');
    off.width = W;
    off.height = H;
    off.getContext('2d')!.putImageData(camToImageData(cam, W, H), 0, 0);
    return off;
  }, [image, cam]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !image || !heatmap) return;
    canvas.width = heatmap.width;
    canvas.height = heatmap.height;
    const ctx = canvas.getContext('2d')!;
    ctx.globalAlpha = 1;
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    if (showCam) {
      ctx.globalAlpha = opacity;
      ctx.drawImage(heatmap, 0, 0);
      ctx.globalAlpha = 1;
    }
  }, [image, heatmap, opacity, showCam]);

  return (
    <div className="gradcam">
      <div className="gradcam-canvas-wrap">
        {!image && <div className="result-state">Loading image…</div>}
        <canvas
          ref={canvasRef}
          className="gradcam-canvas"
          role="img"
          aria-label={`Image with a Grad-CAM overlay for class: ${label}`}
        />
      </div>

      <div className="gradcam-side">
        <div className="controls">
          <label className="toggle">
            <input type="checkbox" checked={showCam} onChange={(e) => setShowCam(e.target.checked)} />
            <span>Show Grad-CAM map</span>
          </label>

          <label className={`slider${showCam ? '' : ' disabled'}`}>
            <span>
              Map transparency (opacity: <strong>{Math.round(opacity * 100)}%</strong>)
            </span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={opacity}
              disabled={!showCam}
              onChange={(e) => setOpacity(Number(e.target.value))}
            />
          </label>

          <div className="legend">
            <div className="legend-bar" style={{ background: jetCssGradient() }} />
            <div className="legend-labels">
              <span>low influence</span>
              <span>high influence</span>
            </div>
          </div>
        </div>

        <div className="explain">
          <h3>What does this map mean?</h3>
          <p>
            Grad-CAM shows <strong>which areas of the image influenced the model's decision the most</strong> for the
            class <em className="class-name">{label}</em>. Warm colors (red, yellow) mark areas with high influence, cool
            colors (blue) areas with low influence.
          </p>
          {backgroundRemoved && (
            <p>
              The model analyzed the photo <strong>with the background removed</strong> (see the control view); the
              map is drawn on the original photo. The frame is not cropped, so both line up exactly.
            </p>
          )}
          <p>
            The model computes the map at a low resolution ({cam.length}×{cam[0]?.length ?? 0}), so here it is smoothed
            (bilinear interpolation) to the image size. It shows an approximate region, not the exact boundaries of the
            disease symptoms.
          </p>
          <p>
            If the red areas lie on the background rather than on the leaf, the result may be unreliable: the model may
            have relied on accidental features of the image.
          </p>
        </div>
      </div>
    </div>
  );
}
