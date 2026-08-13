"""Real-model facial emotion inference for MIRA.

No synthetic fallback is provided: an unavailable model or invalid input returns
a user-safe error dictionary instead of a prediction.
"""
from pathlib import Path

import numpy as np

from utils.constants import FACE_LABELS, FACE_MODEL_PATH
from utils.preprocessing import preprocess_face_image

_cache = {"attempted": False, "model": None, "error": None}
FACE_PREPROCESSING = "Grayscale 96x96, float32, scaled from [0, 255] to [-1, 1], then shaped (1, 96, 96, 1)."


def load_face_model():
    """Load the exported Keras model once; return ``None`` on failure."""
    if _cache["attempted"]:
        return _cache["model"]
    _cache["attempted"] = True
    if not Path(FACE_MODEL_PATH).is_file():
        _cache["error"] = "Trained model file not found. Add the exported Google Colab model files to the models/ directory."
        return None
    try:
        import tensorflow as tf
        _cache["model"] = tf.keras.models.load_model(FACE_MODEL_PATH)
    except Exception:
        _cache["error"] = "The facial model could not be loaded. Check its TensorFlow/Keras compatibility."
    return _cache["model"]


def face_model_error():
    load_face_model()
    return _cache["error"]


def predict_face(image):
    """Return a real facial-model prediction or a safe error dictionary."""
    model = load_face_model()
    if model is None:
        return {"error": face_model_error(), "source": "unavailable"}
    try:
        batch = preprocess_face_image(image)
        if batch.shape != (1, 96, 96, 1):
            return {"error": f"Facial preprocessing produced invalid tensor shape {batch.shape}.", "source": "unavailable"}
        expected_shape = tuple(model.input_shape[1:])
        if tuple(batch.shape[1:]) != expected_shape:
            return {"error": f"Facial model expects input shape {expected_shape}, but configured preprocessing produced {tuple(batch.shape[1:])}.", "source": "unavailable"}
        values = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
        if len(values) != len(FACE_LABELS):
            return {"error": "Facial model output does not match the seven configured emotion classes.", "source": "unavailable"}
        probabilities = {label: float(value) for label, value in zip(FACE_LABELS, values)}
        emotion = max(probabilities, key=probabilities.get)
        return {"emotion": emotion, "confidence": probabilities[emotion], "probabilities": probabilities,
                "source": "model", "preprocessing": FACE_PREPROCESSING}
    except Exception:
        return {"error": "Could not analyze the uploaded image. Verify that it is a valid image and that the exported model matches its Colab preprocessing.", "source": "unavailable"}
