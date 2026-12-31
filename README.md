# MIRA

**Multimodal Intelligent Risk Assessment.** MIRA reads emotion signals from a face and a voice with small models that run on a normal CPU. It combines them with a transparent formula and shows how sure it is. A separate demo turns three scores into a stress level and shows how each score counted.

> MIRA is an experimental pattern-recognition demo. It is **not a diagnostic tool**, and it must not be used to monitor students, employees or anyone else. Expressions and tone do not prove what someone feels.

**Live demo:** not deployed yet

![Combined result](docs/screenshots/combined.png)

| Live face | Voice | Stress check |
|---|---|---|
| ![Face](docs/screenshots/face-live.png) | ![Voice](docs/screenshots/voice.png) | ![Stress check](docs/screenshots/stress.png) |

The face pictures show a NASA portrait played through a simulated camera.

## Run it on Windows

You need [Python 3.13](https://www.python.org/downloads/) (3.12 also works), [Node.js 24](https://nodejs.org/) and Git. No GPU is needed.

```powershell
git clone https://github.com/tanmay03singh27/MIRA.git
cd MIRA
py -3.13 start.py
```

The first start installs everything and takes several minutes. After that, MIRA opens at <http://localhost:8000> in about 20 seconds. If the port is in use, add `--port 8080`. Keep the folder's path under 70 characters, because Windows limits how long file names can be.

With Docker instead:

```powershell
docker build -t mira .
docker run -p 8000:8000 mira
```

## How it works

```mermaid
flowchart LR
  subgraph Browser
    UI[React app]
    WAV[Recording to 16 kHz WAV]
    H[(History, results only)]
  end
  subgraph Server[FastAPI, one process]
    D[Find and crop the face] --> F[Face model]
    W[3 second windows] --> V[Voice model]
    F --> X[Fusion]
    V --> X
    S[Stress model]
  end
  UI -->|photo or frame| D
  UI --> WAV -->|audio| W
  UI -->|three scores| S
  X -->|emotion| UI
  S -->|stress level, separate| UI
  UI --> H
```

Each signal is weighted by how certain it is and, once measured, by how reliable its model is. The stress level is a different kind of quantity, so it never enters the emotion result. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results, honestly

| Model | Reported earlier | Verified on held-out data |
|---|---|---|
| Face (MobileNetV2, 7 emotions) | 49.97% accuracy, not reproduced | Not yet |
| Voice (SVM on MFCCs, 8 emotions) | 70.49% accuracy, **too high** | The same recipe, split by actor: macro-F1 **0.39 ± 0.05** (chance is about 0.12) |
| Stress level (logistic regression) | None | Not yet. The label is probably a formula of its own inputs |
| Fusion | None | Not yet. Labelled "experimental" in the app |

The old voice figure came from a test in which the model already knew every speaker. This is proven, not guessed: the training clips stored inside the saved model come from all 24 actors. The notebooks in [training/](training/README.md) measure every model again on data it has not seen. The full story of each model, including a known wrong answer, is in [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md).

Speed on an AMD Ryzen 7 7435HS (CPU only, 40 requests one at a time, including HTTP):

| Request | p50 | p95 | Target |
|---|---|---|---|
| Face | 54 ms | 73 ms | 300 ms |
| Voice, one 3 s window | 22 ms | 25 ms | 1,500 ms |
| Combined | 92 ms | 108 ms | |

Measure your own machine with `.venv\Scripts\python scripts\measure_latency.py` while MIRA is running.

## Limitations

- The models are weak. The voice recipe is right far less often on new voices than first reported, and the face model reads the smiling portrait above as "uncertain".
- The voice model learned from 24 North American actors performing two sentences. Other accents and natural speech are harder for it.
- Fairness across age, gender, skin tone and accent has not been measured.
- The thresholds for "uncertain" and "signals disagree" are starting points, not tuned values.
- The stress model's training data is probably synthetic. The feature shows a method, not a finding.

## Privacy

Photos and recordings go to the MIRA server, are read once, and are discarded. Nothing is written to a permanent file, and file names are never sent. Results are kept only in your browser, where you can delete them. There are no accounts, cookies or trackers. Camera and microphone start only after you agree, and stop when you leave the screen.

## Development

```powershell
# Tests and checks for the server
.venv\Scripts\python -m pip install -r requirements-dev.txt -c constraints.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m mypy

# Tests and checks for the interface
cd frontend
npm ci
npm run lint
npm run typecheck
npm test
npm run build
npx playwright install chromium
npm run e2e
```

For live reload, run `.venv\Scripts\python -m uvicorn backend.app.main:app --reload` in one window and `npm run dev` in `frontend` in another. The API is documented at `/api/docs` while MIRA runs.

| Folder | Contents |
|---|---|
| `backend/app` | API, models, fusion |
| `backend/tests` | Server tests, run with the real models |
| `frontend` | React app and browser tests |
| `models` | Model files and `manifest.json` with their hashes |
| `artifacts/metrics` | The only source of the numbers on the Model performance screen |
| `training` | Colab notebooks and shared training code |
| `docs` | Architecture, model cards, deployment |

## Credits

| Data or model | Use | Licence |
|---|---|---|
| [RAVDESS](https://zenodo.org/records/1188976), Livingstone and Russo, 2018 | Voice model, fusion test, two test clips in this repository | CC BY-NC-SA 4.0, non-commercial |
| [FER2013](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge), Goodfellow et al., 2013 | Face training notebook | Kaggle competition rules |
| [FER+](https://github.com/microsoft/FERPlus), Barsoum et al., 2016 | Better labels for FER2013 | See its repository |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), Cao et al., 2014 | Cross-dataset voice check | Open Database License |
| [Multimodal mental health assessment dataset](https://www.kaggle.com/datasets/zara2099/multimodal-mental-health-assessment-dataset), zara2099 | Stress model audit | CC0 |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), Shiqi Yu | Face detector | MIT |
| Portrait of Eileen Collins, NASA | Tests and screenshots | Public domain |

Because the voice model was trained on RAVDESS, MIRA is for non-commercial use.
