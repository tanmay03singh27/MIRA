"""Each real model gives the right answer on inputs whose answer is known."""

import joblib
import librosa
import numpy as np
import pytest
import soundfile as sf

from backend.app.ml import face, stress
from backend.app.ml.labels import EMOTIONS, STRESS_LABELS, VOICE_LABELS
from backend.app.ml.preprocess.audio import mfcc40, rich
from backend.app.ml.preprocess.face_image import to_model_input
from backend.app.ml.voice import apply_temperature
from backend.tests.conftest import HAPPY, SURPRISED, noise

SCORES = {"Depression_Score": 10, "Anxiety_Score": 8, "Stress_Score": 12}


def classify(service, value):
    batch = to_model_input(np.full((200, 200, 3), value, np.uint8))
    return face.classify(service.registry.get("face"), batch)


def test_face_reference_outputs(service):
    """Bug 1: scaling twice made every image Angry at about 0.40."""
    black, white = classify(service, 0), classify(service, 255)
    assert max(black, key=black.get) == "angry" and black["angry"] == pytest.approx(0.41, abs=0.02)
    assert max(white, key=white.get) == "happy" and white["happy"] == pytest.approx(0.32, abs=0.02)


def test_face_different_images_differ_clearly(service, portrait):
    prepared = face.prepare(service.registry.get("face_detector"), np.asarray(portrait), 0.7, 0.1)
    photo = face.classify(service.registry.get("face"), prepared.batch)
    black = classify(service, 0)
    assert sum(abs(photo[e] - black[e]) for e in EMOTIONS) > 0.5


def test_same_photo_always_gives_the_same_answer(service, portrait):
    """Bug 9: the saved model applies random flips, rotations and zooms at inference."""
    prepared = face.prepare(service.registry.get("face_detector"), np.asarray(portrait), 0.7, 0.1)
    parts = service.registry.get("face")
    raw = [parts["model"](prepared.batch, training=False).numpy()[0] for _ in range(4)]
    assert np.ptp(raw, axis=0).max() > 0.01, "the saved model is no longer random; the workaround can go"
    ours = [list(face.classify(parts, prepared.batch).values()) for _ in range(4)]
    np.testing.assert_allclose(ours[1:], [ours[0]] * 3, atol=1e-6)


def test_our_forward_pass_equals_the_saved_model_without_augmentation(service, portrait):
    """Keras' own graph with the three augmentation layers turned into pass-throughs."""
    import keras

    prepared = face.prepare(service.registry.get("face_detector"), np.asarray(portrait), 0.7, 0.1)
    parts = service.registry.get("face")
    plain = keras.models.clone_model(parts["model"], call_function=lambda layer, *a, **k: a[0] if type(layer).__name__.startswith("Random") else layer(*a, **k))
    plain.set_weights([w for layer in parts["model"].layers if not type(layer).__name__.startswith("Random") for w in layer.get_weights()])
    expected = plain.predict(prepared.batch, verbose=0)[0]
    np.testing.assert_allclose(list(face.classify(parts, prepared.batch).values()), expected, atol=1e-5)


def test_grad_cam_shape_and_range(service, portrait):
    prepared = face.prepare(service.registry.get("face_detector"), np.asarray(portrait), 0.7, 0.1)
    cam = np.array(face.grad_cam(service.registry.get("face"), prepared.batch, "happy"))
    assert cam.shape == (3, 3) and cam.min() >= 0 and cam.max() == pytest.approx(1)


def test_voice_label_order():
    """Bug 2: RAVDESS codes 01..08 became classes 0..7."""
    assert VOICE_LABELS == ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")


def test_voice_surprised_clip(service):
    result = service.voice(SURPRISED.read_bytes())
    assert result.label == "surprised" and result.confidence == pytest.approx(0.93, abs=0.01)


def test_voice_known_mistake_is_still_there(service):
    """This clip is truly HAPPY. The model says surprised. Recorded, not hidden: see docs/MODEL_CARDS.md."""
    result = service.voice(HAPPY.read_bytes())
    assert result.top_label == "surprised"
    assert result.probabilities["surprised"] == pytest.approx(0.38, abs=0.01)
    assert result.probabilities["sad"] == pytest.approx(0.34, abs=0.01)


@pytest.mark.parametrize("clip", [SURPRISED, HAPPY], ids=["surprised", "happy"])
def test_voice_features_equal_the_training_recipe(clip):
    audio, rate = librosa.load(clip, sr=16_000, duration=3)
    mfcc = librosa.feature.mfcc(y=audio, sr=rate, n_mfcc=20)
    samples, native = sf.read(clip, dtype="float32", always_2d=True)
    ours = mfcc40(samples.mean(axis=1)[: 3 * native], native)
    np.testing.assert_allclose(ours, np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]), rtol=1e-4)


def test_stress_needs_only_the_three_scores(service):
    """Bug 4: the v1 form sent 9 of 21 fields, so it never ran."""
    result = service.stress(SCORES)
    assert result.label in STRESS_LABELS and len(result.filled) == 18
    means = service.registry.get("stress")["pipeline"].named_steps["scaler"].mean_
    assert {f.feature: f.value for f in result.filled}["Sleep_Quality"] == pytest.approx(means[3])


@pytest.mark.parametrize(("share", "label"), [(0.02, "Healthy"), (0.98, "Severe_Stress")])
def test_stress_extremes(service, share, label):
    assert service.stress({"Depression_Score": 35 * share, "Anxiety_Score": 24 * share, "Stress_Score": 39 * share}).label == label


def test_stress_contributions_are_exact(service):
    result = service.stress({**SCORES, "Sleep_Quality": 2})
    pipeline = service.registry.get("stress")["pipeline"]
    row = {c.feature: c.value for c in result.contributions}
    import pandas as pd

    score = pipeline.decision_function(pd.DataFrame([row], columns=stress.NAMES))[0][STRESS_LABELS.index(result.label)]
    assert sum(c.contribution for c in result.contributions) + result.intercept == pytest.approx(score)
    assert all(c.contribution == pytest.approx(0) for c in result.contributions if c.filled)


def test_stress_feature_table_matches_model(service):
    pipeline = joblib.load(service.registry.dir / "tabular_logistic_model.pkl")
    assert list(pipeline.feature_names_in_) == stress.NAMES
    for feature, mean in zip(stress.FEATURES, pipeline.named_steps["scaler"].mean_, strict=True):
        assert feature.low < mean < feature.high


def test_temperature_keeps_the_order_and_one_changes_nothing():
    p = np.array([[0.7, 0.2, 0.1]])
    np.testing.assert_allclose(apply_temperature(p, 1.0), p)
    softer = apply_temperature(p, 2.0)[0]
    assert softer.sum() == pytest.approx(1) and 0.7 > softer[0] > softer[1] > softer[2]


def test_rich_features_are_finite_and_fixed_length():
    for seconds in (1, 3):
        values = rich(noise(seconds), 16_000)
        assert values.shape == (154,) and np.isfinite(values).all()
