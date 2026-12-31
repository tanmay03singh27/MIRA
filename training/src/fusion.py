"""Compare ways of joining face and voice on RAVDESS videos, where both come from the same moment."""

import subprocess

import cv2
import numpy as np
import soundfile as sf
from sklearn.metrics import f1_score

from backend.app.errors import NoFace
from backend.app.ml import face, voice
from backend.app.ml.fusion import fuse, js_divergence
from backend.app.ml.labels import EMOTIONS, VOICE_LABELS, VOICE_TO_SHARED
from backend.app.ml.preprocess.audio import split_windows


def shared_target(ravdess_class: int) -> int:
    return EMOTIONS.index(VOICE_TO_SHARED[VOICE_LABELS[ravdess_class]])


def face_from_video(registry, path: str, per_second: int = 4, seconds: float = 3.0) -> np.ndarray | None:
    """Average of the app's own face pipeline over a few frames. None when no frame has a face."""
    video = cv2.VideoCapture(path)
    step = max(1, round((video.get(cv2.CAP_PROP_FPS) or 30) / per_second))
    rows, i = [], 0
    while i < step * per_second * seconds:
        ok, frame = video.read()
        if not ok:
            break
        if i % step == 0:
            try:
                prepared = face.prepare(registry.get("face_detector"), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 0.7, 0.1)
                rows.append(list(face.classify(registry.get("face"), prepared.batch).values()))
            except NoFace:
                pass
        i += 1
    video.release()
    return np.mean(rows, axis=0) if rows else None


def voice_from_video(registry, path: str, wav: str) -> np.ndarray:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", wav], check=True)
    samples, rate = sf.read(wav, dtype="float32")
    spec = registry.entries["voice"].spec
    result = voice.predict_windows(
        registry.get("voice"), split_windows(samples, rate, 0.001), rate, spec.get("feature_set", "mfcc40"), spec.get("temperature", 1.0)
    )
    return np.array([result["shared_probabilities"][e] for e in EMOTIONS])


def fixed(face_p: np.ndarray, voice_p: np.ndarray, face_weight: float) -> np.ndarray:
    return face_weight * face_p + (1 - face_weight) * voice_p


def app_formula(face_p: np.ndarray, voice_p: np.ndarray, reliability: dict[str, float] | None) -> np.ndarray:
    def one(f, v):
        out = fuse({"face": dict(zip(EMOTIONS, f, strict=True)), "voice": dict(zip(EMOTIONS, v, strict=True))}, reliability, 0, 1)
        return list(out["probabilities"].values())

    return np.array([one(f, v) for f, v in zip(face_p, voice_p, strict=True)])


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    return float(f1_score(y, p.argmax(axis=1), average="macro", labels=sorted(set(y)), zero_division=0))


def learn_weight(face_p: np.ndarray, voice_p: np.ndarray, y: np.ndarray) -> float:
    """VALIDATION actors only."""
    grid = np.linspace(0, 1, 21)
    return float(grid[int(np.argmax([macro_f1(y, fixed(face_p, voice_p, w)) for w in grid]))])


def learn_uncertain_threshold(p: np.ndarray, y: np.ndarray, target_accuracy: float) -> float:
    """Lowest threshold at which the answers still given reach the target. VALIDATION actors only."""
    top, right = p.max(axis=1), p.argmax(axis=1) == y
    for t in np.arange(0.15, 0.95, 0.05):
        kept = top >= t
        if kept.sum() >= 10 and right[kept].mean() >= target_accuracy:
            return round(float(t), 2)
    return 0.95


def learn_disagreement_threshold(face_p: np.ndarray, voice_p: np.ndarray, p: np.ndarray, y: np.ndarray) -> float:
    """The divergence that best separates wrong from right answers (Youden's J). VALIDATION actors only."""
    d = np.array([js_divergence(f, v) for f, v in zip(face_p, voice_p, strict=True)])
    wrong = p.argmax(axis=1) != y
    if wrong.all() or not wrong.any():
        raise ValueError("Every validation answer is right, or every one is wrong, so no threshold can be learned.")
    grid = np.arange(0.05, 1, 0.05)
    return round(float(grid[int(np.argmax([(d > t)[wrong].mean() - (d > t)[~wrong].mean() for t in grid]))]), 2)


def bootstrap_gain(y: np.ndarray, actors: np.ndarray, a: np.ndarray, b: np.ndarray, seed: int, rounds: int = 2000) -> tuple[float, float]:
    """95% interval for macro-F1(a) - macro-F1(b), resampling whole ACTORS because clips of one actor are alike."""
    rng, names = np.random.default_rng(seed), np.unique(actors)
    gains = []
    for _ in range(rounds):
        rows = np.concatenate([np.flatnonzero(actors == n) for n in rng.choice(names, len(names))])
        gains.append(macro_f1(y[rows], a[rows]) - macro_f1(y[rows], b[rows]))
    low, high = np.percentile(gains, [2.5, 97.5])
    return float(low), float(high)
