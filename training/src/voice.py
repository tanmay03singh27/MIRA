"""RAVDESS and CREMA-D loading, actor-wise evaluation, and the candidate voice models."""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from backend.app.ml.preprocess.audio import FEATURE_SETS

CREMA = {"ANG": "angry", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}


def list_ravdess(folder: Path, extension: str = "wav") -> pd.DataFrame:
    """File names read modality-channel-emotion-intensity-statement-repetition-actor. Emotion 01..08 becomes 0..7."""
    rows = []
    for path in sorted(folder.rglob(f"*.{extension}")):
        parts = path.stem.split("-")
        if len(parts) == 7 and parts[1] == "01":  # speech, not song
            rows.append({"path": str(path), "modality": parts[0], "y": int(parts[2]) - 1, "actor": int(parts[6])})
    frame = pd.DataFrame(rows, columns=["path", "modality", "y", "actor"])
    # The Kaggle copy holds every clip twice (in a second, nested folder).
    return frame.loc[~frame["path"].map(lambda p: Path(p).name).duplicated()].reset_index(drop=True)


def list_crema(folder: Path) -> pd.DataFrame:
    rows = [{"path": str(p), "label": CREMA[p.stem.split("_")[2]], "actor": int(p.stem.split("_")[0])} for p in sorted(folder.rglob("*.wav"))]
    return pd.DataFrame(rows, columns=["path", "label", "actor"])


def first_window(path: str) -> tuple[np.ndarray, int]:
    """The first 3 seconds, mono: what the current model was trained on."""
    rate = sf.info(path).samplerate
    samples, rate = sf.read(path, frames=3 * rate, dtype="float32", always_2d=True)
    return samples.mean(axis=1), rate


def features(paths, feature_set: str, jobs: int = -1) -> np.ndarray:
    """Uses the app's own feature code, so training and serving cannot differ."""
    return np.stack(Parallel(n_jobs=jobs)(delayed(lambda p: FEATURE_SETS[feature_set](*first_window(p)))(p) for p in paths))


def split_by_actor(frame: pd.DataFrame, config: dict) -> dict[str, np.ndarray]:
    """Row indices. No actor appears in two parts."""
    val, test = set(config["val_actors"]), set(config["test_actors"])
    if val & test:
        raise ValueError("An actor is in both validation and test.")
    actor = frame["actor"]
    return {"val": np.flatnonzero(actor.isin(val)), "test": np.flatnonzero(actor.isin(test)), "train": np.flatnonzero(~actor.isin(val | test))}


def candidate(name: str, seed: int) -> tuple[Pipeline, dict]:
    if name == "svm":
        return Pipeline([("scaler", StandardScaler()), ("model", SVC(class_weight="balanced", random_state=seed))]), {
            "model__C": [1, 10, 30],
            "model__gamma": ["scale", 0.003, 0.01],
        }
    if name == "boosting":
        return Pipeline([("scaler", StandardScaler()), ("model", HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, max_iter=100))]), {
            "model__learning_rate": [0.05, 0.1],
            "model__max_leaf_nodes": [7, 15],
        }
    raise ValueError(name)


def v1_recipe() -> Pipeline:
    """Exactly the settings found inside audio_svm_model.pkl."""
    return Pipeline([("scaler", StandardScaler()), ("model", SVC(C=10, class_weight="balanced", random_state=42))])


def _jobs(pipeline: Pipeline, jobs: int) -> int:
    """Boosting already uses every core for one fit; several at once would only compete."""
    return 1 if isinstance(pipeline.named_steps.get("model"), HistGradientBoostingClassifier) else jobs


def nested_scores(pipeline: Pipeline, grid: dict | None, x: np.ndarray, y: np.ndarray, actors: np.ndarray, folds: int, jobs: int = -1) -> np.ndarray:
    """Macro-F1 per outer fold. Tuning sees only the outer training actors, and splits those by actor too."""
    scores = []
    for train, test in GroupKFold(folds).split(x, y, actors):
        assert not set(actors[train]) & set(actors[test])
        model = pipeline
        if grid:
            model = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=GroupKFold(4), n_jobs=_jobs(pipeline, jobs))
            model.fit(x[train], y[train], groups=actors[train])
        else:
            model.fit(x[train], y[train])
        scores.append(f1_score(y[test], model.predict(x[test]), average="macro"))
    return np.array(scores)


def tune_and_fit(pipeline: Pipeline, grid: dict, x: np.ndarray, y: np.ndarray, actors: np.ndarray, jobs: int = -1) -> tuple[Pipeline, dict]:
    """Final fit on the training actors, with probabilities switched on for the app."""
    search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=GroupKFold(4), n_jobs=_jobs(pipeline, jobs)).fit(x, y, groups=actors)
    best = search.best_estimator_
    if isinstance(best.named_steps["model"], SVC):
        best.set_params(model__probability=True)
        best.fit(x, y)
    return best, search.best_params_
