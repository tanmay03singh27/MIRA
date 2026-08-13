"""Audio-model loading and inference.

The verified Colab pipeline uses 20 MFCC means followed by 20 MFCC standard
deviations from 16 kHz audio limited to three seconds.
"""
from pathlib import Path
import numpy as np

from utils.constants import AUDIO_MODEL_PATH, AUDIO_SCALER_PATH, AUDIO_LABELS

_model_cache = {"attempted": False, "value": None, "error": None}
_scaler_cache = {"attempted": False, "value": None, "error": None}
AUDIO_PREPROCESSING = "librosa.load(sr=16000, duration=3); 20 MFCC means followed by 20 MFCC standard deviations."


def _load(cache, path, kind):
    if cache["attempted"]:
        return cache["value"]
    cache["attempted"] = True
    if not Path(path).is_file():
        cache["error"] = "Trained model files not found. Add the exported Google Colab model files to the models/ directory."
        return None
    try:
        import joblib
        cache["value"] = joblib.load(path)
    except Exception:
        cache["error"] = f"The {kind} could not be loaded. Check its joblib/scikit-learn compatibility."
    return cache["value"]


def load_audio_model():
    return _load(_model_cache, AUDIO_MODEL_PATH, "audio model")


def load_audio_scaler():
    return _load(_scaler_cache, AUDIO_SCALER_PATH, "audio scaler")


def audio_model_error():
    load_audio_model(); load_audio_scaler()
    return _model_cache["error"] or _scaler_cache["error"]


def extract_audio_features(audio_path):
    """Extract the verified 40-feature vector used by the exported SVM."""
    import librosa

    audio, sample_rate = librosa.load(audio_path, sr=16000, duration=3)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=20)
    features = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])
    if features.shape != (40,):
        raise ValueError(f"Expected 40 MFCC features, received {features.shape}.")
    return features


def predict_audio(audio_path):
    """Return real SVM output only when the exact pipeline is verified."""
    model, scaler = load_audio_model(), load_audio_scaler()
    if model is None or scaler is None:
        return {"error": audio_model_error(), "source": "unavailable"}
    try:
        features = extract_audio_features(audio_path).reshape(1, -1)
        if getattr(scaler, "n_features_in_", 40) != 40:
            return {"error": "Audio scaler does not expect the verified 40-feature MFCC vector.", "source": "unavailable"}
        if getattr(model, "n_features_in_", 40) != 40:
            return {"error": "Audio model does not expect the verified 40-feature MFCC vector.", "source": "unavailable"}
        transformed = scaler.transform(features)
        predicted = model.predict(transformed)[0]
        label = AUDIO_LABELS.get(int(predicted), str(predicted))
        result = {"emotion": label, "confidence": None, "probabilities": None, "decision_scores": None, "source": "model"}
        if hasattr(model, "predict_proba"):
            values = model.predict_proba(transformed)[0]
            result["probabilities"] = {AUDIO_LABELS.get(int(c), str(c)): float(v) for c, v in zip(model.classes_, values)}
            result["confidence"] = result["probabilities"].get(label)
        elif hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function(transformed)).reshape(-1)
            classes = np.atleast_1d(model.classes_)
            result["decision_scores"] = {AUDIO_LABELS.get(int(c), str(c)): float(v) for c, v in zip(classes, scores)}
        result["preprocessing"] = AUDIO_PREPROCESSING
        return result
    except Exception:
        return {"error": "Could not analyze the uploaded audio with the exported model.", "source": "unavailable"}
