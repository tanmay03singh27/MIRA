# Architecture

One FastAPI process serves the API and the built React app. There is no database, queue or second service: nothing needs to be stored, and one CPU handles a request in under 100 ms.

## Path of a request

1. **Limits** (`backend/app/limits.py`). Every POST must state its size, which is checked before the body is read. A sliding window allows 240 requests per minute per client; live face mode uses about 120.
2. **Validation** (`backend/app/api/`). Uploads are capped at 5 MB for images and 10 MB for audio. Stress scores are checked against ranges built from one feature table.
3. **Thread pool** (`api/deps.py`). Inference blocks, so it runs on two worker threads. The event loop stays free for other requests.
4. **Service** (`service.py`). Decodes, runs the model and builds the response. It contains no HTTP code, so tests can call it directly.
5. **Errors** (`errors.py`). Every failure has the shape `{"code": "...", "message": "..."}`. Unexpected causes go to the log. User data never does.

## Loading models

`ml/registry.py` reads `models/manifest.json` and, for each file:

- **checks the SHA-256 before loading it**, because unpickling a changed `.pkl` file can run any code
- loads it once and runs it once at startup, so the first user does not wait
- keeps the app running if a model is missing or broken, and shows the reason in `/health` and on the Overview screen
- tries a failed model again when its file changes, or after 30 seconds

## Face

`ml/preprocess/face_image.py`, `ml/face.py`

Decode by real content → apply EXIF rotation → YuNet finds faces → square crop with 10% margin → 96×96 grey → raw 0-255 values → model.

- **Raw pixels.** The model's first layer scales them. Version 1 scaled twice, so every photo came out "Angry" at about 0.40.
- **Augmentation is skipped.** The model was saved with `training=True` fixed on its random flip, rotation and zoom layers. Calling it normally distorts each photo at random. `_features()` steps over those layers and leaves the weights unchanged.
- **XLA.** TensorFlow's Windows build needs about 360 ms for this small network. Compiled with XLA it takes about 20 ms, and the outputs differ by less than one millionth.
- **Grad-CAM** uses the last feature map, which is 3×3, so the picture is coarse. The gradient is taken before softmax.

## Voice

`ml/preprocess/audio.py`, `ml/voice.py`

Decode from memory → mono → 3 second windows → 16 kHz → 20 MFCC means and 20 standard deviations → scaler → SVM → average over windows.

- **Formats.** WAV, MP3, FLAC and OGG are read by libsndfile, which is part of the Python package. M4A was removed because it needs ffmpeg.
- **Recordings.** Browsers record WebM or MP4. The browser converts them to 16 kHz mono WAV before upload.
- **Windows.** The model only ever saw 3 seconds of audio. A tail shorter than 1.5 seconds is dropped, because padding or stretching it would create input unlike the training data.
- **Silence.** Quiet windows are left out. A fully silent clip is refused.

## Fusion

`ml/fusion.py`. For each available signal *m*, face or voice:

```
P(y) = Σ w_m · P_m(y)
w_m  = r_m · c_m / Σ (r_k · c_k)
c_m  = max(0.05, 1 − H(P_m) / log 7)
```

- **c, certainty:** 1 when all probability is on one emotion, 0.05 when it is spread evenly. An unsure model says little.
- **r, reliability:** macro-F1 on held-out data, read from `artifacts/metrics/`. It is used only when *both* current model versions have such a score. Until then it is 1 for both, and the result says "experimental, not yet validated".
- **Labels:** the voice model's "calm" is added to "neutral", so both signals share seven labels.
- **Disagreement:** Jensen-Shannon divergence in bits, from 0 (same) to 1 (no overlap).
- **Uncertain:** shown when the top probability is below the threshold.

Certainty is not correctness. A model can be confidently wrong, which is why reliability is part of the formula and why calibration is part of training.

**Why stress is not fused.** The stress model predicts a *level* (Healthy to Severe), not an emotion. There is no sound way to turn "moderate stress" into a probability of "sad". It is shown next to the emotion.

## Frontend

React, TypeScript, Vite, Tailwind, TanStack Query and Recharts. The buttons and dialogs follow shadcn/ui: small components kept in this repository, built on Radix.

- `hooks/useMedia.ts` owns the camera or microphone and always releases it, also when permission arrives after the user has left.
- `hooks/useLiveFace.ts` takes the next frame only after the last answer, so at most one request is open. Readings are smoothed as `new = old + 0.4 × (reading − old)`. The timeline shows them before smoothing.
- `components/SignalTimeline.tsx` is the shared view of seven emotions over time. Each emotion has its own labelled lane, so colour is never the only cue. The palette was checked for colour-blind separation.
- `lib/store.ts` keeps settings and results in `localStorage`. Photos and sound are never stored.

## Decisions

| Decision | Instead of | Why |
|---|---|---|
| FastAPI and React | Streamlit | Streamlit reruns the whole script on each interaction, which does not suit a live camera |
| One process | Microservices | One small server is enough, and there is less to break |
| XLA | ONNX Runtime | Met the speed target with one argument, no extra package and no second copy of the model |
| Models in Git | Download at start | 24 MB in total, and a fresh clone works offline |
| Manifest and JSON metrics | MLflow or DVC | Enough for four small models |
| Exact coefficients | SHAP | For logistic regression, coefficient × standardised value is already the exact answer |
