"""Voice emotion: an RBF SVM on MFCC statistics, averaged over 3 s windows."""

from typing import Any

import numpy as np

from backend.app.ml.labels import VOICE_LABELS, voice_to_shared
from backend.app.ml.preprocess.audio import FEATURE_SETS, Window


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Soften (above 1) or sharpen (below 1) confidence without changing which label is on top."""
    scaled = np.log(np.clip(probabilities, 1e-12, 1)) / temperature
    scaled = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return scaled / scaled.sum(axis=1, keepdims=True)


def predict_windows(parts: dict[str, Any], windows: list[Window], rate: int, feature_set: str = "mfcc40", temperature: float = 1.0) -> dict[str, Any]:
    scaler, model = parts["scaler"], parts["model"]
    if list(model.classes_) != list(range(len(VOICE_LABELS))):
        raise ValueError("The voice model's classes are not 0..7.")

    voiced = [w for w in windows if not w.silent]
    features = np.stack([FEATURE_SETS[feature_set](w.samples, rate) for w in voiced])
    per_window = iter(apply_temperature(model.predict_proba(scaler.transform(features)), temperature))

    rows, timeline = [], []
    for window in windows:
        shared = None
        if not window.silent:
            row = next(per_window)
            rows.append(row)
            shared = voice_to_shared(dict(zip(VOICE_LABELS, map(float, row), strict=True)))
        timeline.append({"start": window.start, "end": window.end, "silent": window.silent, "probabilities": shared})

    probabilities = dict(zip(VOICE_LABELS, map(float, np.mean(rows, axis=0)), strict=True))
    top = max(probabilities, key=probabilities.__getitem__)
    return {
        "top_label": top,
        "confidence": probabilities[top],
        "probabilities": probabilities,
        "shared_probabilities": voice_to_shared(probabilities),
        "windows": timeline,
    }
