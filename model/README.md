# Model do aplikacji — Własna CNN (LeafNet)

Pliki:
- `model.onnx`: model (uruchamiany przez `onnxruntime-node` albo `onnxruntime-web`),
- `model_meta.json`: kolejność i polskie nazwy klas, parametry przetwarzania zdjęcia, metryki,
- `samples/` + `samples_expected.json`: obrazy testowe z oczekiwanymi wynikami (do testów aplikacji).

## Kontrakt wejścia/wyjścia (identyczny dla każdego modelu — podmiana modelu = podmiana model.onnx + model_meta.json)
Wejście `image`: Float32 [1, 3, 224, 224], NCHW, kanały RGB:
1. wczytaj zdjęcie, usuń kanał alfa (RGB), przeskaluj do 224×224 BEZ zachowania proporcji (fit: fill),
2. każdy piksel: (wartość/255 − mean[c]) / std[c], mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225],
3. ułóż kanałami: najpierw cała płaszczyzna R, potem G, potem B.

Wyjścia:
- `probs` [1, 15]: prawdopodobieństwa klas w kolejności `model_meta.json → classes[].index`,
- `cams` [1, 15, 7, 7]: mapa uwagi dla każdej klasy. Dla klasy wybranej przez model weź `cams[0, k]`, podziel przez
  jej maksimum, przeskaluj 7×7 → rozmiar zdjęcia (interpolacja dwuliniowa), nałóż jako półprzezroczystą mapę cieplną.

## Sprawdzony fragment (Node.js, onnxruntime-node + sharp) — wyniki zgodne z Pythonem co do ~1e-7
```js
import ort from 'onnxruntime-node';
import sharp from 'sharp';
const S = 224, mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
const session = await ort.InferenceSession.create('model/model.onnx');
const { data } = await sharp(imageBuffer).removeAlpha()
  .resize(S, S, { fit: 'fill', kernel: 'linear' }).raw().toBuffer({ resolveWithObject: true });
const x = new Float32Array(3 * S * S);
for (let i = 0; i < S * S; i++) for (let c = 0; c < 3; c++) x[c * S * S + i] = (data[i * 3 + c] / 255 - mean[c]) / std[c];
const out = await session.run({ image: new ort.Tensor('float32', x, [1, 3, S, S]) });
const probs = out.probs.data;                       // Float32Array(15)
const top = probs.indexOf(Math.max(...probs));
const cam = out.cams.data.slice(top * 49, top * 49 + 49);   // 7×7 dla klasy top-1 (wierszami)
```
Uwaga: zdjęcia z telefonu mogą mieć obrót zapisany w EXIF — użyj `sharp(buf).rotate()` przed `removeAlpha()`.

## Testy poprawności (obowiązkowe)
Dla `sample_gradient.png`, `sample_leaf.png`, `sample_noise.png` (już 224×224, bez skalowania) wynik `probs` aplikacji
musi się zgadzać z `samples_expected.json` z tolerancją 1e-4, a `cam_top1` z tolerancją 1e-3. To sprawdza normalizację
i kolejność kanałów. Dla `sample_leaf_256.png` (wymaga skalowania) wystarczy ta sama klasa top-1.

## Ograniczenia modelu (pokaż w aplikacji)
- Model uczony na zdjęciach PlantVillage: pojedynczy liść na jednolitym tle, w warunkach laboratoryjnych.
  Zdjęcia z pola (wiele liści, złożone tło) mogą być rozpoznawane gorzej.
- Rozpoznaje tylko 15 klas (papryka, ziemniak, pomidor). Inny gatunek zostanie przypisany do najbliższej z tych klas.
- Gdy najwyższe prawdopodobieństwo < 0.6, oznacz wynik jako niepewny.

## Polecenie dla Claude Code (przykład)
Zbuduj aplikację webową w Node.js (Express + onnxruntime-node + sharp; frontend: HTML/CSS/JS bez frameworka albo
React), która: (1) pozwala wgrać zdjęcie liścia (przycisk + przeciągnij i upuść), (2) wysyła je do POST /api/predict,
(3) backend przetwarza zdjęcie dokładnie wg kontraktu z README.md i uruchamia model.onnx, (4) zwraca top-3 klasy
(polska nazwa, prawdopodobieństwo), flagę „niepewny wynik” i mapę CAM 7×7 dla klasy top-1, (5) frontend pokazuje
zdjęcie z nałożoną mapą Grad-CAM (suwak przezroczystości), wyniki jako paski prawdopodobieństwa i informację
o modelu z model_meta.json, (6) zawiera test automatyczny porównujący wyniki z samples_expected.json.
Model i metadane wczytuj z katalogu `model/`, tak aby podmiana modelu wymagała tylko podmiany tych dwóch plików.
