# Leaf Disease Recognition: web app (milestone 3)

The app recognizes diseases of pepper, potato and tomato leaves (15 classes, PlantVillage dataset) from a photo.
Before prediction the leaf is separated from its **background**: the model receives the photo with the background
replaced by a uniform fill, and a control view shows the result. Each result comes with a **Grad-CAM** explanation
drawn on the original photo. Class names are shown exactly as in the dataset
(e.g. `Tomato_Late_blight`, `Pepper__bell___healthy`).

- **Backend** (`server/`): TypeScript, Express, `onnxruntime-node`, `sharp`, `multer`.
- **Frontend** (`client/`): React + Vite + TypeScript.
- **Model** (`model/`): `model.onnx` + `model_meta.json` (contract described in [model/README.md](model/README.md)).

## Requirements

- Node.js ≥ 20 (tested on Node 26) and npm.

## Installation

```bash
npm install
npm run setup:bg-model   # downloads the ISNet weights (~170 MB) for AI background removal
```

Without `setup:bg-model` the app still works, but only the color-based background removal is available.

> npm 11 may print an `install-scripts … not yet covered by allowScripts` warning for `onnxruntime-node`
> and `esbuild`. On Windows/macOS/Linux (CPU) this is harmless: the required binaries ship with the packages.

## Running

| Command         | What it does                                                                                 |
| --------------- | -------------------------------------------------------------------------------------------- |
| `npm run dev`   | development mode: backend (`tsx watch`, port **3000**) and Vite (port **5173**) together     |
| `npm run build` | type-checks and builds the frontend into `client/dist` and the backend into `server/dist`    |
| `npm start`     | production mode: a single Express server (port 3000) serves the API and the built frontend   |
| `npm test`      | model tests (agreement with `samples_expected.json`) and API tests                           |

**Development mode:** open <http://localhost:5173>. Vite proxies `/api/*` requests to Express.

**Production mode:**

```bash
npm run build
npm start          # → http://localhost:3000
```

Optional environment variables:

- `PORT`: Express port (default `3000`; the Vite proxy uses the same value),
- `MODEL_DIR`: model directory (default `model/`, relative to the project root or absolute),
- `BG_MODEL_PATH`: ISNet weights (default `bg-model/isnet-general-use.onnx`).

## Swapping the model

The model is loaded **once at startup** from the `model/` directory. To use a different model:

1. Replace `model/model.onnx` and `model/model_meta.json` with the new files. The model must follow the same contract:
   input `image` `[1, 3, H, W]`, outputs `probs` `[1, K]` and `cams` `[1, K, h, w]`.
2. (Recommended) also replace `model/samples/` and `model/samples_expected.json` with files for the new model,
   then run `npm test`.
3. Restart the server (`npm run dev` / `npm start`).

No code changes are needed. The input size, `mean`/`std`, the number and names of classes, the "healthy" flag,
the uncertainty threshold and the metrics are all read from `model_meta.json`. The CAM size is read from the model
output. Class names shown in the app come from `classes[].id`. Instead of overwriting files you can also point to
another directory: `MODEL_DIR=path/to/model npm start`.

## Background removal

The model receives the photo **without its background**; the photo preview and the Grad-CAM view show the original.
Code: [server/src/background.ts](server/src/background.ts). Two segmentation methods:

**AI (default): ISNet** (`isnet-general-use`, [DIS](https://github.com/xuebinqin/DIS)), a neural network for
foreground segmentation, run with `onnxruntime-node` (~1–2 s per photo on CPU). Input: RGB resized to 1024×1024,
divided by the image maximum, minus 0.5; the output map is min-max normalized, thresholded at 50%, and resized back to
the photo's aspect ratio. Weights are downloaded by `npm run setup:bg-model` (SHA-256 checked) into `bg-model/`, which
is not committed. ISNet occasionally keeps only the most "salient" part of a big leaf; when its leaf area is less than
half of the color-based one, the color-based mask is used instead and the control view says so.

**Color-based (fallback / alternative)**: background colors are estimated from the image border (k-means in CIE Lab),
each pixel's distance to them is thresholded with Otsu's method, then morphological cleanup. Fast (~0.1 s), no model
needed, but tends to include shadows.

Common post-processing: keep the main region(s), fill holes (pale lesions inside the leaf stay part of it), and skip
removal when the leaf covers less than 2% or more than 97% of the image.

The image is first prepared exactly per the contract (224×224, "fill" resize), then background pixels are blended with
the fill color using the mask (soft edges). The frame is **not cropped**, so the CAM computed on the background-free
input lines up with the original photo.

Fill options (`bgFill`):

- `plantvillage` (default): average background color of PlantVillage photos, rgb(140, 129, 135), measured on 60 images,
- `own`: the average color of this photo's own background,
- `neutral`: the normalization mean (≈ 0 after normalization), `black`, `white`.

### Evaluation (60 PlantVillage photos, 4 per class)

Photos from [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset), compared with the
dataset's own segmented versions as reference masks.

| Segmentation | Mask IoU vs reference (mean / median) | Time per photo |
| ------------ | ------------------------------------- | -------------- |
| color-based  | 0.890 / 0.917                         | ~0.1 s         |
| ISNet        | 0.912 / 0.945                         | ~1.6 s         |

| Model input                                  | Accuracy |
| -------------------------------------------- | -------- |
| original photo (no removal)                  | 100%     |
| ISNet / color-based + neutral fill           | 45%      |
| reference mask + neutral fill                | 48%      |
| ISNet + black fill                           | 32%      |
| ISNet (+ fallback) + `plantvillage` fill     | 80%      |
| color-based + `plantvillage` fill            | 88%      |
| ISNet (+ fallback) + `own` fill              | 92%      |

Conclusions:

- The classifier relies on the PlantVillage background: with a neutral or black fill it fails even with a near-perfect
  mask. The fill color matters more than the mask quality.
- ISNet produces cleaner masks (no shadows, fewer misses), but the classifier was trained on photos *with* shadows, so
  on PlantVillage photos the color-based mask (which keeps shadows) classifies slightly better.
- The `own` fill scores highest partly because it keeps each photo's background color, which in PlantVillage is
  correlated with the class (a known bias of the dataset). `plantvillage` is the default because it puts every leaf on
  the same training-like background.
- The 60 photos are probably part of the training set (100% without removal), so absolute numbers are optimistic;
  the comparison between variants is what matters.

The control view in the UI (next to the photo) shows the model input or the mask, the method used, the leaf area,
the fill color and the time taken. It also has the on/off switch and the method and fill selectors; changing them
re-runs the analysis.

## API

### `POST /api/predict`

A `multipart/form-data` request with an **`image`** field (JPG/PNG/WEBP, max. 10 MB) and optional fields:

- `removeBackground`: `true` (default) or `false`; with `false` the result is exactly the contract result,
- `bgMethod`: `ai` (default when the ISNet weights are installed) or `color`,
- `bgFill`: `plantvillage` (default), `own`, `neutral`, `black` or `white`.

### `GET /api/background-options`

Available segmentation methods (`ai` is unavailable without the weights), defaults and fill options.

Preprocessing (as specified in `model/README.md`): rotate by EXIF → remove the alpha channel →
resize to 224×224 without keeping the aspect ratio (bilinear) → (background removal, see above) →
`(x/255 − mean)/std` → NCHW layout (R, G, B).

Response (abridged):

```json
{
  "top3": [
    { "index": 7, "name": "Tomato_Late_blight", "healthy": false, "probability": 0.566 },
    { "index": 1, "name": "Pepper__bell___healthy", "healthy": true, "probability": 0.291 },
    { "index": 14, "name": "Tomato_healthy", "healthy": true, "probability": 0.082 }
  ],
  "top1": { "...": "same as top3[0]" },
  "uncertain": true,
  "healthy": false,
  "threshold": 0.6,
  "cam": [[0.12, 0.21, "…7 values"], "…7 rows"],
  "camSize": { "height": 7, "width": 7 },
  "timeMs": 21.5,
  "timing": { "preprocessMs": 8.1, "backgroundMs": 60.2, "inferenceMs": 13.4 },
  "image": { "width": 224, "height": 224 },
  "background": {
    "requested": true,
    "applied": true,
    "reason": null,
    "method": "ai",
    "methodLabel": "AI (ISNet)",
    "note": null,
    "fill": "plantvillage",
    "fillColor": [140, 129, 135],
    "foregroundRatio": 0.3,
    "cutout": "data:image/jpeg;base64,…",
    "mask": "data:image/png;base64,…"
  }
}
```

- `name`: the class name exactly as in the dataset (`classes[].id` in `model_meta.json`),
- `uncertain`: `true` when the top-1 probability is below `low_confidence_threshold` (0.6),
- `healthy`: whether the top-1 class is a healthy leaf,
- `cam`: the 7×7 CAM for the top-1 class, with negative values clipped to 0 and divided by the maximum (range 0–1),
- `timeMs`: prediction time in ms (preprocessing + background removal + model),
- `background`: whether removal was requested and applied (`reason` if not), the method actually used (`note`
  explains a fallback to the color-based mask), leaf area, fill, and the control-view
  images: `cutout` (what the model sees, longer side ≤ 640 px) and `mask` (white = leaf).

Errors are returned as JSON `{ "error": "<readable message>", "code": "…" }`:

| Situation                       | HTTP status |
| ------------------------------- | ----------- |
| no file                         | 400         |
| file is not a valid image       | 400         |
| wrong format (e.g. GIF, BMP)    | 415         |
| file larger than 10 MB          | 413         |
| invalid `removeBackground`, `bgMethod` or `bgFill` | 400 |
| `bgMethod=ai` without the ISNet weights | 400 |

The format is checked twice: first by MIME type, then by the actual file content (`sharp`).

### `GET /api/model`

Information from `model_meta.json`: model id and display name, number of parameters, test metrics,
uncertainty threshold and the class list (dataset names, healthy flag, test F1).

## Tests

`npm test` (Node test runner + `tsx`):

- **`server/test/model.test.ts`**: runs the model on `model/samples/` and compares the results with
  `model/samples_expected.json`:
  - 224×224 images (`exact_check: true`): `probs` within **1e-4**, `cam_top1` within **1e-3**,
  - 256×256 image: top-1 class only.

  These use the contract path (no background removal), because the expected values were computed that way.
- **`server/test/background.test.ts`**: background removal on synthetic leaves with a known mask (IoU > 0.95 on a
  light and a dark background, leaf touching the edge, pale lesion kept inside the leaf, no leaf → not applied, mask
  resizing, EXIF rotation), ISNet on a synthetic leaf (IoU > 0.9; skipped if the weights are not installed), the
  AI → color-based fallback rule, the fills, and `predict()` with and without removal.
- **`server/test/api.test.ts`**: tests the endpoints: a valid prediction (PNG, WEBP) with dataset class names,
  EXIF rotation, background removal on/off, available methods, errors (no file, GIF, a file pretending to be a PNG,
  a file > 10 MB, invalid options, AI method not installed) and 404 for an unknown path.

## Frontend

- **Upload**: button and drag-and-drop, preview, format and size validation in the browser.
- **Background removal (control view)**: next to the photo: the model input or the mask, method used, leaf area,
  fill color, on/off switch, method and fill selectors.
- **Result**: the dataset class name with a healthy/diseased label, confidence, probability bars for the top 3,
  a warning for uncertain results, a loading state and the prediction time.
- **Grad-CAM**: the image with the map overlaid on a `<canvas>`. The 7×7 CAM is upscaled bilinearly to the image size
  and colored with the "jet" colormap. There is also an opacity slider, a show/hide toggle, a legend and a short
  explanation. Very large photos are drawn at up to 1600 px on the longer side.

## Project structure

```
leaf_app/
├── package.json            # shared dependencies and scripts
├── model/                  # model.onnx, model_meta.json, samples/, samples_expected.json
├── bg-model/               # ISNet weights for AI background removal (downloaded, not committed)
├── scripts/
│   └── setup-bg-model.ts   # downloads + verifies the ISNet weights
├── server/
│   ├── src/
│   │   ├── index.ts        # server startup, loads the model once
│   │   ├── app.ts          # Express: /api/predict, /api/model, errors, static files
│   │   ├── model.ts        # preprocessing, ONNX inference, top-3, CAM
│   │   ├── background.ts   # leaf segmentation (ISNet, color-based) and background replacement
│   │   └── paths.ts        # paths (MODEL_DIR, client/dist)
│   └── test/               # model.test.ts, background.test.ts, api.test.ts
└── client/
    ├── index.html
    ├── vite.config.ts      # /api → Express proxy
    └── src/
        ├── App.tsx
        ├── api.ts          # API calls, file validation
        ├── cam.ts          # bilinear interpolation + jet colormap
        └── components/     # UploadZone, BackgroundView, ResultPanel, GradCamView
```
