"""Photo bytes -> upright RGB image -> detected faces -> the 96x96 grayscale crop the model expects."""

import io
import threading
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.app.errors import InvalidImage

FORMATS = ("JPEG", "PNG", "WEBP")
INPUT_SIZE = 96
_detector_lock = threading.Lock()  # a YuNet detector keeps its input size as state

Box = tuple[int, int, int, int]  # x, y, width, height


def decode_image(data: bytes, max_pixels: int) -> np.ndarray:
    """Decode by real content, not extension, and apply the EXIF rotation phones write."""
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            if image.width * image.height > max_pixels:  # header only, before decoding any pixels
                raise InvalidImage(f"The image has too many pixels (limit {max_pixels // 1_000_000} megapixels).")
            return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImage("This file is not a readable JPEG, PNG or WebP image.") from exc


def _detect_at(detector: Any, bgr: np.ndarray, max_side: int, min_score: float) -> list[Box]:
    height, width = bgr.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    small = cv2.resize(bgr, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    with _detector_lock:
        detector.setInputSize((small.shape[1], small.shape[0]))
        detector.setScoreThreshold(min_score)
        _, found = detector.detect(small)
    boxes: list[Box] = []
    for row in found if found is not None else []:
        x1, y1 = max(0, round(float(row[0]) / scale)), max(0, round(float(row[1]) / scale))
        x2 = min(width, round(float(row[0] + row[2]) / scale))
        y2 = min(height, round(float(row[1] + row[3]) / scale))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)


def detect_faces(detector: Any, rgb: np.ndarray, min_score: float) -> list[Box]:
    """Faces, largest first. The second, smaller pass catches faces that fill the frame."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return _detect_at(detector, bgr, 640, min_score) or _detect_at(detector, bgr, 320, min_score)


def square_crop_box(box: Box, margin: float) -> Box:
    """Square around the face centre. It may extend past the image; crop_square pads it."""
    x, y, w, h = box
    side = max(1, round(max(w, h) * (1 + 2 * margin)))
    return round(x + w / 2 - side / 2), round(y + h / 2 - side / 2), side, side


def crop_square(rgb: np.ndarray, box: Box) -> np.ndarray:
    x, y, side, _ = box
    height, width = rgb.shape[:2]
    left, top = max(0, -x), max(0, -y)
    right, bottom = max(0, x + side - width), max(0, y + side - height)
    inside = rgb[max(0, y) : min(height, y + side), max(0, x) : min(width, x + side)]
    return cv2.copyMakeBorder(inside, top, bottom, left, right, cv2.BORDER_REPLICATE)


def to_model_input(rgb: np.ndarray) -> np.ndarray:
    """RAW 0-255 float32, shape (1, 96, 96, 1).

    Do not scale here: the model's first layer already maps 0-255 to -1..1. Scaling twice
    squeezes every image to almost the same value, which made every photo "Angry" in v1.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    shrinking = gray.shape[0] > INPUT_SIZE
    gray = cv2.resize(gray, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    return gray.astype(np.float32)[None, :, :, None]
