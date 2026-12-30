"""Face emotion: detect, crop, classify, and explain with Grad-CAM."""

import functools
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.app.errors import NoFace
from backend.app.ml.labels import EMOTIONS
from backend.app.ml.preprocess import face_image


@dataclass
class PreparedFace:
    batch: np.ndarray
    face: face_image.Box
    crop: face_image.Box
    others: list[face_image.Box]
    width: int
    height: int


def prepare(detector_parts: dict[str, Any], rgb: np.ndarray, min_score: float, margin: float) -> PreparedFace:
    faces = face_image.detect_faces(detector_parts["detector"], rgb, min_score)
    if not faces:
        raise NoFace("No face was found. Use a clear, front-facing photo with good light.")
    crop = face_image.square_crop_box(faces[0], margin)
    batch = face_image.to_model_input(face_image.crop_square(rgb, crop))
    return PreparedFace(batch, faces[0], crop, faces[1:], rgb.shape[1], rgb.shape[0])


def _features(model: Any, x: Any) -> tuple[Any, list[Any]]:
    """Run up to the last convolutional feature map. Returns it and the layers that remain.

    The random flip, rotation and zoom layers are skipped on purpose. The model was saved with
    training=True fixed on them, so calling the model directly distorts every photo at random, and
    the same photo can come back angry, happy or neutral. The weights are not changed.
    """
    layers = model.layers
    backbone_at = next(i for i, layer in enumerate(layers) if hasattr(layer, "layers"))
    for layer in layers[1:backbone_at]:
        kind = type(layer).__name__
        if kind.startswith("Random"):
            continue
        x = layer([x, x, x]) if kind == "Concatenate" else layer(x)
    return layers[backbone_at](x, training=False), layers[backbone_at + 1 :]


@functools.lru_cache(maxsize=2)
def _compiled(model: Any) -> Any:
    """The forward pass, compiled by XLA.

    Plain TensorFlow convolutions are slow in the Windows build (360 ms per face here); compiled
    they take about 20 ms with the same output (tested). XLA needs a fixed shape, so batch size is 1.
    """
    import tensorflow as tf

    def forward(x: Any) -> Any:
        y, head = _features(model, x)
        for layer in head:
            y = layer(y, training=False)
        return y

    return tf.function(forward, jit_compile=True, input_signature=[tf.TensorSpec((1, 96, 96, 1), tf.float32)])


@functools.lru_cache(maxsize=2)
def _compiled_cam(model: Any) -> Any:
    import tensorflow as tf

    def cam(x: Any, class_index: Any) -> Any:
        features, head = _features(model, x)
        with tf.GradientTape() as tape:
            tape.watch(features)
            y = features
            for layer in head[:-1]:
                y = layer(y, training=False)
            # Score before softmax: after it, a confident class has almost no gradient left.
            scores = tf.matmul(y, head[-1].kernel) + head[-1].bias
            score = tf.gather(scores[0], class_index)
        weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2), keepdims=True)
        return tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0]

    signature = [tf.TensorSpec((1, 96, 96, 1), tf.float32), tf.TensorSpec((), tf.int32)]
    return tf.function(cam, jit_compile=True, input_signature=signature)


def classify(parts: dict[str, Any], batch: np.ndarray) -> dict[str, float]:
    values = _compiled(parts["model"])(batch).numpy()[0]
    return dict(zip(EMOTIONS, map(float, values), strict=True))


def grad_cam(parts: dict[str, Any], batch: np.ndarray, label: str) -> list[list[float]]:
    """How strongly each region of the last feature map pushed the score of `label` up (0..1).

    MobileNetV2 reduces a 96x96 input to 3x3, so this is a coarse map by construction.
    """
    cam = _compiled_cam(parts["model"])(batch, EMOTIONS.index(label)).numpy()
    peak = float(cam.max())
    return (cam / peak if peak > 0 else cam).astype(float).tolist()
