# Changelog

## 2.0.0 - unreleased

### Fixed

Each problem was first reproduced with a failing test (commit `e9a5368`), except the ninth, which the new tests revealed.

1. Every photo came out "Angry" at about 0.40, because pixels were scaled twice.
2. Every voice label was shifted by one. A surprised clip was shown as "Disgust".
3. The whole photo was squeezed into the model. The face is now found and cropped, and a picture without a face gives no emotion.
4. The questionnaire never ran, because the form sent 9 of 21 values. Three are now required, and every value filled in is listed.
5. The questionnaire's ranges were wrong and it named clinical scales it does not match.
6. Comments and documents contradicted the code. The unused "risk score" weights are gone.
7. Uploaded recordings were kept under the user's file name. Uploads are now read in memory and discarded.
8. Errors were hidden, and a failed model load lasted until restart. Causes are now logged, and loading is tried again.
9. The same photo could give a different emotion each time, because the face model was saved with random distortion switched on.

### Added

- FastAPI backend with typed errors, upload limits, rate limiting and SHA-256 checks before loading models.
- Fusion of face and voice, weighted by certainty, with a disagreement warning and an "uncertain" result.
- React interface with ten screens, live camera, recording, a signal timeline and explanations.
- Colab notebooks that split by actor, calibrate, and replace a model only if it wins on held-out data.
- `training/voice_leak_check.py`, which shows that the reported 70.49% was measured on voices the model had already heard. Split by actor, the recipe reaches macro-F1 0.39.
- Tests, GitHub Actions, Docker, one-command start, model cards.
- The four model files, so a fresh clone works.

### Changed

- The face model is compiled with XLA. On the development machine, a face request went from 416 ms to 54 ms (p50).

### Removed

- The Streamlit app.
- M4A upload, which needs ffmpeg.

## 1.0.0 - 2026-08-13

- Streamlit prototype.
