"""Which RAVDESS actors did the shipped v1 voice model train on?

A support vector machine keeps some of its training clips inside itself, as support vectors.
Matching them to the dataset shows which clips, and so which actors, it has already heard.

    .venv\\Scripts\\python -m training.voice_leak_check path\\to\\unzipped\\ravdess
"""

import sys
from pathlib import Path

import joblib
import numpy as np

from training.src import voice
from training.src.common import ROOT


def main(folder: Path) -> None:
    clips = voice.list_ravdess(folder)
    if len(clips) != 1440:
        raise SystemExit(f"Expected the 1,440 RAVDESS speech clips, found {len(clips)}.")
    scaler = joblib.load(ROOT / "models/audio_scaler.pkl")
    model = joblib.load(ROOT / "models/audio_svm_model.pkl")
    points = scaler.transform(voice.features(clips["path"], "mfcc40", jobs=4))

    distances = np.linalg.norm(model.support_vectors_[:, None, :] - points[None], axis=2)
    nearest = distances.argmin(axis=1)
    exact = distances.min(axis=1) < 0.05
    labels = np.repeat(model.classes_, model.n_support_)
    heard = set(nearest[exact].tolist())
    actors = clips["actor"].iloc[sorted(heard)]

    print(f"Support vectors: {len(exact)}, matched to a clip: {exact.sum()}")
    print(f"Typical distance: {np.median(distances.min(axis=1)):.5f} to the match, {np.median(np.sort(distances, axis=1)[:, 1]):.2f} to the next clip")
    print(f"Label agreement: {(clips['y'].to_numpy()[nearest[exact]] == labels[exact]).mean():.1%}")
    print(f"Actors the model has heard: {actors.nunique()} of 24")
    for name in ("03-01-08-02-02-02-24.wav", "03-01-03-01-01-01-01.wav"):
        row = next(i for i, p in enumerate(clips["path"]) if Path(p).name == name)
        print(f"{name}: {'in the training data' if row in heard else 'not a support vector, so not shown to be in the training data'}")
    wrong = int((model.predict(points) != clips["y"]).sum())
    print(f"Wrong answers on all 1,440 clips: {wrong}. The reported 70.49% on 288 test clips means {round(288 * (1 - 0.7049))}.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
