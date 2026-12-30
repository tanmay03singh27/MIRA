"""FER2013 loading, the two candidate networks, progressive fine-tuning, and a clean export."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from backend.app.ml.labels import EMOTIONS

# FER2013's own numbering is NOT alphabetical, unlike the app's label order.
FER_NAMES = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
FERPLUS = {"neutral": "neutral", "happiness": "happy", "surprise": "surprise", "sadness": "sad", "anger": "angry", "disgust": "disgust", "fear": "fear"}
FERPLUS_OTHER = ("contempt", "unknown", "NF")


def load_fer(csv: Path, ferplus_csv: Path | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Returns train / val / test as (images uint8 [n,48,48,1], app label indices), without repeats across splits.

    PublicTest is validation. PrivateTest is the official test split: use it once.
    """
    frame = pd.read_csv(csv)
    frame.columns = [c.strip() for c in frame.columns]
    if ferplus_csv:
        votes = pd.read_csv(ferplus_csv)
        if len(votes) != len(frame):
            raise ValueError("The FER+ file must have one row per FER2013 row, in the same order.")
        winner = votes[[*FERPLUS, *FERPLUS_OTHER]].idxmax(axis=1)
        frame["label"] = winner.map(FERPLUS).to_numpy()  # contempt, unknown and "no face" become NaN
    else:
        frame["label"] = [FER_NAMES[i] for i in frame["emotion"]]
    # A picture kept in an earlier split of this order is removed from the later ones, so test stays whole.
    frame["order"] = frame["Usage"].map({"PrivateTest": 0, "PublicTest": 1, "Training": 2})
    frame = frame.dropna(subset=["label"]).sort_values("order", kind="stable")
    before = len(frame)
    frame = frame.drop_duplicates("pixels")
    print(f"Removed {before - len(frame)} repeated pictures")
    splits = {}
    for name, usage in (("train", "Training"), ("val", "PublicTest"), ("test", "PrivateTest")):
        part = frame[frame["Usage"] == usage]
        images = np.stack([np.array(p.split(), dtype=np.uint8) for p in part["pixels"]]).reshape(-1, 48, 48, 1)
        splits[name] = images, np.array([EMOTIONS.index(label) for label in part["label"]])
    return splits


def build(backbone: str, size: int, dropout: float, weights: str | None = "imagenet"):
    """Raw 0-255 grey picture in, seven probabilities out. No augmentation layer inside, ever:
    v1 saved them with training=True, which made its predictions random."""
    import keras
    from keras import layers

    inputs = keras.Input((size, size, 1))
    if backbone == "mobilenet_v2":
        x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)
        network = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False, weights=weights)
    elif backbone == "efficientnet_b0":  # rescales 0-255 itself
        x = inputs
        network = keras.applications.EfficientNetB0(input_shape=(size, size, 3), include_top=False, weights=weights)
    else:
        raise ValueError(backbone)
    x = layers.Concatenate()([x, x, x])
    x = network(x, training=False)  # BatchNorm statistics stay frozen, also while fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(len(EMOTIONS), activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs), network


def dataset(images, y, size: int, batch: int, augment: bool, seed: int):
    """Augmentation happens here, outside the model."""
    import tensorflow as tf
    from keras import layers

    steps = [
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(0.05, seed=seed),
        layers.RandomZoom(0.1, seed=seed),
        layers.RandomContrast(0.15, seed=seed, value_range=(0, 255)),
    ]

    def prepare(x, label):
        x = tf.image.resize(tf.cast(x, tf.float32), (size, size))
        if augment:
            for step in steps:
                x = step(x, training=True)
            x = tf.clip_by_value(x, 0, 255)
        return x, tf.one_hot(label, len(EMOTIONS))

    data = tf.data.Dataset.from_tensor_slices((images, y))
    if augment:
        data = data.shuffle(len(y), seed=seed)
    return data.batch(batch).map(prepare, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def train(model, network, splits, config: dict) -> list[dict]:
    """Head first, then ever more of the backbone with a lower learning rate. Returns the training curves."""
    import keras

    size, batch, seed = config["image_size"], config["batch_size"], config["seed"]
    train_set = dataset(*splits["train"], size, batch, True, seed)
    val_set = dataset(*splits["val"], size, batch, False, seed)
    y = splits["train"][1]
    present = np.unique(y)
    weights = dict(zip(present.tolist(), compute_class_weight("balanced", classes=present, y=y).tolist(), strict=True))
    if config["loss"] == "focal":
        loss = keras.losses.CategoricalFocalCrossentropy(gamma=2.0, label_smoothing=config["label_smoothing"])
    else:
        loss = keras.losses.CategoricalCrossentropy(label_smoothing=config["label_smoothing"])

    curves: list[dict] = []
    for stage in config["stages"]:
        first = round(len(network.layers) * (1 - stage["unfreeze"]))
        network.trainable = True
        for i, layer in enumerate(network.layers):
            layer.trainable = i >= first and not isinstance(layer, keras.layers.BatchNormalization)
        model.compile(
            keras.optimizers.AdamW(stage["learning_rate"], weight_decay=config["weight_decay"]),
            loss=loss,
            metrics=["accuracy", keras.metrics.F1Score(average="macro", name="macro_f1")],
        )
        history = model.fit(
            train_set,
            validation_data=val_set,
            epochs=stage["epochs"],
            class_weight=weights,
            verbose=2,
            callbacks=[
                keras.callbacks.EarlyStopping("val_macro_f1", mode="max", patience=config["patience"], restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.3, patience=2),
            ],
        ).history
        for i in range(len(history["loss"])):
            curves.append(
                {"epoch": len(curves) + 1, **{k: round(float(history[k][i]), 4) for k in ("loss", "val_loss", "accuracy", "val_accuracy", "val_macro_f1")}}
            )
    return curves


def predict(model, images: np.ndarray, size: int) -> np.ndarray:
    return model.predict(dataset(images, np.zeros(len(images), int), size, 128, False, 0), verbose=0)


def predict_current_app_model(images: np.ndarray, size: int = 96) -> np.ndarray:
    """The model now in the app, run the way the app runs it (without its built-in augmentation)."""
    import tensorflow as tf

    from backend.app.ml import face
    from backend.app.ml.registry import Registry
    from training.src.common import ROOT

    parts = Registry(ROOT / "models").get("face")
    resized = tf.image.resize(tf.cast(images, tf.float32), (size, size)).numpy()
    return np.array([list(face.classify(parts, picture[None]).values()) for picture in resized])


def export(model, backbone: str, config: dict, temperature: float, path: Path) -> None:
    """Rebuild in float32 (training used mixed precision) and fold the temperature into the last layer."""
    import keras

    keras.mixed_precision.set_global_policy("float32")
    clean, _ = build(backbone, config["image_size"], config["dropout"], weights=None)
    clean.set_weights(model.get_weights())
    last = clean.layers[-1]
    last.set_weights([w / temperature for w in last.get_weights()])
    clean.save(path)
