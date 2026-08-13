"""
preprocessing.py
=================
Shared, isolated preprocessing helpers for images and audio.

Keeping preprocessing here (rather than inline in the services) means
that when the real trained models are dropped in, any preprocessing
mismatch can be fixed in ONE place without touching service logic.
"""

import io
import os
import numpy as np
from PIL import Image

from utils.constants import FACE_INPUT_SIZE, FACE_COLOR_MODE, AUDIO_SAMPLE_RATE


# --------------------------------------------------------------------
# Image preprocessing
# --------------------------------------------------------------------
def load_image_from_bytes(file_bytes):
    """
    Safely load an uploaded image file into a PIL Image.
    Raises a ValueError with a clean message on failure — callers
    should catch this and show a friendly UI message.
    """
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.load()  # force-read to catch truncated/corrupt files early
        return image
    except Exception as exc:
        raise ValueError(f"Could not read image file: {exc}")


def preprocess_face_image(image, target_size=None, color_mode=None):
    """
    Apply the verified Colab inference pipeline for the facial emotion model.

    Returns a numpy array shaped (1, H, W, C) ready for model.predict().

    The original notebook specifies grayscale 96x96 input, float32 conversion,
    and scaling from [0, 255] to [-1, 1] before prediction.
    """
    target_size = target_size or FACE_INPUT_SIZE
    color_mode = color_mode or FACE_COLOR_MODE

    if color_mode == "grayscale":
        image = image.convert("L")
    else:
        image = image.convert("RGB")

    image = image.resize((target_size[1], target_size[0]))  # PIL wants (W, H)

    arr = np.asarray(image, dtype=np.float32)
    if color_mode == "grayscale":
        arr = (arr / 127.5) - 1.0

    if color_mode == "grayscale":
        arr = np.expand_dims(arr, axis=-1)  # (H, W, 1)

    arr = np.expand_dims(arr, axis=0)  # (1, H, W, C)
    return arr


# --------------------------------------------------------------------
# Audio preprocessing
# --------------------------------------------------------------------
def save_temp_audio(file_bytes, filename, upload_dir):
    """
    Persist an uploaded audio file to disk so librosa can read it by path.
    Returns the saved file path.
    """
    os.makedirs(upload_dir, exist_ok=True)
    safe_name = os.path.basename(filename)
    save_path = os.path.join(upload_dir, safe_name)
    with open(save_path, "wb") as f:
        f.write(file_bytes)
    return save_path


def validate_audio_extension(filename, allowed_extensions=None):
    """
    Basic extension check before attempting to decode audio.
    """
    allowed_extensions = allowed_extensions or {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
    ext = os.path.splitext(filename)[1].lower()
    if ext not in allowed_extensions:
        raise ValueError(
            f"Unsupported audio format '{ext}'. "
            f"Supported formats: {', '.join(sorted(allowed_extensions))}"
        )
    return ext
