"""Score-based questionnaire assessment using the exported logistic model.

This service reports a questionnaire-derived assessment, never a diagnosis.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from utils.constants import TABULAR_MODEL_PATH, TABULAR_LABELS, TABULAR_REQUIRED_FEATURES

_cache = {"attempted": False, "model": None, "error": None}


def load_tabular_model():
    if _cache["attempted"]:
        return _cache["model"]
    _cache["attempted"] = True
    if not Path(TABULAR_MODEL_PATH).is_file():
        _cache["error"] = "Trained model files not found. Add the exported Google Colab model files to the models/ directory."
        return None
    try:
        import joblib
        _cache["model"] = joblib.load(TABULAR_MODEL_PATH)
    except Exception:
        _cache["error"] = "The tabular model could not be loaded. Check its joblib/scikit-learn compatibility."
    return _cache["model"]


def tabular_model_error():
    load_tabular_model()
    return _cache["error"]


def _feature_order(model):
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return [str(name) for name in names]
    return list(TABULAR_REQUIRED_FEATURES) if getattr(model, "n_features_in_", None) == len(TABULAR_REQUIRED_FEATURES) else None


def predict_tabular(input_data):
    """Return a real score-based assessment or an explanatory error result."""
    model = load_tabular_model()
    if model is None:
        return {"error": tabular_model_error(), "source": "unavailable"}
    if not isinstance(input_data, dict):
        return {"error": "Questionnaire values must be provided as named fields.", "source": "unavailable"}
    missing_required = [name for name in TABULAR_REQUIRED_FEATURES if input_data.get(name) is None]
    if missing_required:
        return {"error": "Tabular assessment needs all verified input fields before it can run.",
                "missing_fields": missing_required, "source": "unavailable"}
    order = _feature_order(model)
    if order != TABULAR_REQUIRED_FEATURES:
        return {"error": "The exported tabular model does not match the verified 18-field notebook contract and was not used for prediction.",
                "source": "unavailable"}
    try:
        row = pd.DataFrame([[float(input_data[name]) for name in order]], columns=order)
        raw_class = model.predict(row)[0]
        predicted_class = str(raw_class)
        result = {"predicted_class": predicted_class, "probabilities": None, "feature_order": order, "source": "model"}
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(row)[0]
            classes = getattr(model, "classes_", TABULAR_LABELS)
            result["probabilities"] = {str(c): float(p) for c, p in zip(classes, probabilities)}
        return result
    except Exception:
        return {"error": "Could not run the score-based assessment with the exported tabular model.", "source": "unavailable"}
