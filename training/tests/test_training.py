"""Checks the training code on small made-up inputs. No number from here is ever reported as a result."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from backend.app.ml import face as app_face
from backend.app.ml import voice as app_voice
from backend.app.ml.labels import EMOTIONS, STRESS_LABELS
from backend.app.ml.preprocess.audio import Window
from backend.app.ml.registry import Registry
from backend.app.ml.stress import FEATURES, NAMES
from training.src import common, face, fusion, stress, voice

RNG = np.random.default_rng(0)


@pytest.fixture
def export(tmp_path, monkeypatch):
    shutil.copytree(common.ROOT / "models", tmp_path / "models", ignore=shutil.ignore_patterns("*.keras", "*.pkl"))
    monkeypatch.setattr(common, "ROOT", tmp_path)
    return common.Export("test")


def fer_files(folder, rows=30):
    pixels = [" ".join(map(str, RNG.integers(0, 256, 48 * 48))) for _ in range(rows)]
    pixels[0] = pixels[-1]  # the same picture in Training and PrivateTest
    usage = ["Training"] * 16 + ["PublicTest"] * 7 + ["PrivateTest"] * 7
    frame = pd.DataFrame({"emotion": [i % 7 for i in range(rows)], " Usage": usage, " pixels": pixels})
    frame.to_csv(folder / "fer.csv", index=False)
    columns = [*face.FERPLUS, *face.FERPLUS_OTHER]
    votes = np.zeros((rows, len(columns)), int)
    votes[np.arange(rows), [i % 7 for i in range(rows)]] = 10
    votes[1] = np.eye(len(columns), dtype=int)[columns.index("NF")] * 10
    pd.DataFrame(votes, columns=columns).to_csv(folder / "plus.csv", index=False)
    return folder / "fer.csv", folder / "plus.csv"


def test_fer_labels_and_duplicates(tmp_path):
    fer, plus = fer_files(tmp_path)
    splits = face.load_fer(fer)
    assert [len(splits[s][1]) for s in ("train", "val", "test")] == [15, 7, 7]  # the repeat left train, not test
    # Row 16 is FER class 2 (fear), rows 18 and 20 are 4 (sad) and 6 (neutral) in FER's own order.
    assert [EMOTIONS[i] for i in splits["val"][1]] == ["fear", "happy", "sad", "surprise", "neutral", "angry", "disgust"]
    assert len(face.load_fer(fer, plus)["train"][1]) == 14  # the "no face" row is dropped too


@pytest.mark.parametrize("backbone", ["mobilenet_v2", "efficientnet_b0"])
def test_exported_face_model_runs_in_the_app(export, tmp_path, backbone):
    config = {"image_size": 96, "dropout": 0.3}
    model, _ = face.build(backbone, 96, 0.3, weights=None)
    face.export(model, backbone, config, 2.0, export.dir / "models/face_new.keras")
    export.manifest("face", "face-2.0.0", {"model": "face_new.keras"})
    registry = Registry(export.dir / "models")
    parts = registry.get("face")
    batch = RNG.uniform(0, 255, (1, 96, 96, 1)).astype(np.float32)
    ours = np.array(list(app_face.classify(parts, batch).values()))
    expected = app_voice.apply_temperature(model.predict(batch, verbose=0), 2.0)[0]
    np.testing.assert_allclose(ours, expected, atol=1e-4)
    assert registry.version("face") == "face-2.0.0"
    assert np.array(app_face.grad_cam(parts, batch, "sad")).shape == (3, 3)
    assert not any(type(layer).__name__.startswith("Random") for layer in parts["model"].layers)


def test_face_training_loop_runs(tmp_path):
    splits = face.load_fer(fer_files(tmp_path)[0])
    model, network = face.build("mobilenet_v2", 32, 0.1, weights=None)
    config = common.load_config("face") | {"image_size": 32, "batch_size": 8, "stages": [{"unfreeze": 0.1, "learning_rate": 0.001, "epochs": 1}]}
    curves = face.train(model, network, splits, config)
    assert curves[0]["epoch"] == 1 and "val_macro_f1" in curves[0]
    assert face.predict(model, splits["test"][0], 32).shape == (7, 7)


def ravdess(folder):
    (folder / "copy").mkdir()
    for actor in range(1, 25):
        name = f"03-01-{actor % 8 + 1:02d}-01-01-01-{actor:02d}.wav"
        (folder / name).touch()
    (folder / "copy" / name).touch()  # the Kaggle archive repeats every file
    (folder / "03-02-01-01-01-01-01.wav").touch()  # song
    return voice.list_ravdess(folder)


def test_ravdess_names_and_actor_split(tmp_path):
    frame = ravdess(tmp_path)
    assert len(frame) == 24 and set(frame["y"]) == set(range(8))
    parts = voice.split_by_actor(frame, common.load_config("voice"))
    actors = {k: set(frame["actor"].iloc[v]) for k, v in parts.items()}
    assert not (actors["train"] & actors["val"] or actors["train"] & actors["test"] or actors["val"] & actors["test"])
    assert [len(actors[k]) for k in ("train", "val", "test")] == [16, 4, 4]


def test_fusion_and_voice_use_the_same_actors():
    a, b = common.load_config("voice"), common.load_config("fusion")
    assert a["val_actors"] == b["val_actors"] and a["test_actors"] == b["test_actors"]


def test_voice_model_runs_in_the_app(export):
    import joblib

    y, actors = np.tile(np.arange(8), 24), np.repeat(np.arange(24), 8)
    x = RNG.normal(size=(192, 154)) + y[:, None] * 0.3
    scores = voice.nested_scores(voice.v1_recipe(), None, x, y, actors, 4)
    assert scores.shape == (4,)
    pipeline, grid = voice.candidate("svm", 0)
    best, _ = voice.tune_and_fit(pipeline, {"model__C": grid["model__C"][:2]}, x, y, actors, jobs=1)
    joblib.dump(best.named_steps["scaler"], export.dir / "models/voice_scaler.pkl")
    joblib.dump(best.named_steps["model"], export.dir / "models/voice_model.pkl")
    export.manifest("voice", "voice-2.0.0", {"scaler": "voice_scaler.pkl", "model": "voice_model.pkl"}, feature_set="rich", temperature=1.5)
    registry = Registry(export.dir / "models")
    window = Window(0, 3, RNG.normal(0, 0.1, 48_000).astype(np.float32), False)
    spec = registry.entries["voice"].spec
    result = app_voice.predict_windows(registry.get("voice"), [window], 16_000, spec["feature_set"], spec["temperature"])
    assert sum(result["probabilities"].values()) == pytest.approx(1)


def test_temperature_fixes_overconfidence():
    y = RNG.integers(0, 3, 3000)
    honest = np.full((3000, 3), 0.2)
    shown = np.where(RNG.random(3000) < 0.6, y, (y + RNG.integers(1, 3, 3000)) % 3)
    honest[np.arange(3000), shown] = 0.6
    overconfident = app_voice.apply_temperature(honest, 0.4)
    t = common.fit_temperature(overconfident, y)
    assert t == pytest.approx(2.5, rel=0.15)
    assert common.calibration_error(app_voice.apply_temperature(overconfident, t), y) < common.calibration_error(overconfident, y)


def test_metrics_file_has_what_the_app_reads(export):
    y = np.arange(70) % 7
    p = np.eye(7)[y] * 0.7 + 0.3 / 7
    result = common.evaluate(y, p, list(EMOTIONS))
    export.metrics("face", "face", "face-2.0.0", result, "made up", "none", [])
    body = json.loads((export.dir / "artifacts/metrics/face.json").read_text())
    assert body["status"] == "held_out" and body["metrics"]["macro_f1"] == 1 and len(body["confusion_matrix"]["matrix"]) == 7
    export.card("face", "Face", {"Data": "made up"}, result, ["none"])
    assert export.zip().exists()


def test_fusion_learning():
    y = np.tile(np.arange(7), 20)
    good, bad = np.eye(7)[y] * 0.6 + 0.4 / 7, np.full((140, 7), 1 / 7)
    assert fusion.learn_weight(good, bad, y) > 0 and fusion.macro_f1(y, fusion.fixed(good, bad, 1)) == 1
    assert fusion.app_formula(good, bad, None).shape == (140, 7)
    assert fusion.learn_uncertain_threshold(good, y, 0.7) == 0.15
    low, high = fusion.bootstrap_gain(y, np.repeat(np.arange(4), 35), good, bad, 0, rounds=50)
    assert 0 < low <= high


def test_stress_audit_finds_a_formula():
    frame = pd.DataFrame({f.name: RNG.uniform(f.low, f.high, 800) for f in FEATURES})
    score = frame[NAMES[:3]].to_numpy() @ np.array(stress.WEIGHTS)
    frame["Label"] = np.array(STRESS_LABELS)[np.digitize(score, np.quantile(score, [0.25, 0.5, 0.75]))]
    column = stress.check_columns(frame)
    y = frame[column].to_numpy()
    assert column == "Label" and stress.formula_accuracy(frame, y) > 0.95
    assert stress.without_scores(frame, y, 0, permutations=20)["p_value"] > 0.01
    assert stress.uniform_check(frame)["distance_from_uniform"].max() < 0.1
    with pytest.raises(ValueError, match="not the training dataset"):
        stress.check_columns(frame.drop(columns="GSR_Level"))


@pytest.mark.parametrize("name", ["face_train", "voice_train", "fusion_eval", "stress_audit"])
def test_notebooks_are_valid_python_and_use_real_functions(name):
    """Catches typos and renamed helpers without downloading any data."""
    import ast

    modules = {"common": common, "face": face, "voice": voice, "fusion": fusion, "stress": stress}
    notebook = json.loads((common.ROOT / f"training/{name}.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == []
        # Shell lines (! and %) become "pass" so the rest can be parsed.
        lines = [line[: len(line) - len(line.lstrip())] + "pass" if line.lstrip()[:1] in ("!", "%") else line for line in "".join(cell["source"]).split("\n")]
        for node in ast.walk(ast.parse("\n".join(lines))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
                assert hasattr(modules[node.value.id], node.attr), f"{node.value.id}.{node.attr}"
