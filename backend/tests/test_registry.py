"""Missing, altered and broken model files. Uses copies of the small models only."""

import hashlib
import json
import logging
import shutil

import pytest

from backend.app.config import ROOT
from backend.app.errors import ModelUnavailable
from backend.app.ml import registry as registry_module
from backend.app.ml.registry import Registry

STRESS = "tabular_logistic_model.pkl"


@pytest.fixture
def folder(tmp_path):
    shutil.copy(ROOT / "models/manifest.json", tmp_path)
    shutil.copy(ROOT / "models" / STRESS, tmp_path)
    return tmp_path


def test_manifest_hashes_match_every_shipped_file():
    for spec in json.loads((ROOT / "models/manifest.json").read_text())["models"]:
        for item in spec["files"]:
            assert hashlib.sha256((ROOT / "models" / item["file"]).read_bytes()).hexdigest() == item["sha256"], item["file"]


def test_missing_model_is_reported_and_others_work(folder):
    registry = Registry(folder)
    registry.load_all()
    status = {m["id"]: m["status"] for m in registry.statuses()}
    assert status == {"face": "missing", "voice": "missing", "stress": "ready", "face_detector": "missing"}
    with pytest.raises(ModelUnavailable, match=r"face_emotion_model_best\.keras is not in the models folder"):
        registry.get("face")


def test_altered_file_is_never_unpickled(folder, monkeypatch):
    (folder / STRESS).write_bytes(b"altered")
    monkeypatch.setitem(registry_module.LOADERS, "joblib", lambda _: pytest.fail("loaded a file with a wrong hash"))
    with pytest.raises(ModelUnavailable, match="does not match the hash"):
        Registry(folder).get("stress")


def test_load_failure_logs_the_cause_and_recovers(folder, caplog):
    """Bug 8: v1 hid the cause and kept the failure until restart."""
    good = (folder / STRESS).read_bytes()
    manifest = json.loads((folder / "manifest.json").read_text())
    broken = b"not a pickle"
    item = next(m for m in manifest["models"] if m["id"] == "stress")["files"][0]
    item["sha256"] = hashlib.sha256(broken).hexdigest()
    (folder / STRESS).write_bytes(broken)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    registry = Registry(folder)
    with caplog.at_level(logging.ERROR), pytest.raises(ModelUnavailable, match="could not be loaded"):
        registry.get("stress")
    assert any(r.exc_info for r in caplog.records)

    item["sha256"] = hashlib.sha256(good).hexdigest()
    registry.entries["stress"].spec["files"][0]["sha256"] = item["sha256"]
    (folder / STRESS).write_bytes(good)
    assert registry.get("stress")["pipeline"] is not None


def test_model_is_loaded_once(folder, monkeypatch):
    calls = []
    original = registry_module.LOADERS["joblib"]
    monkeypatch.setitem(registry_module.LOADERS, "joblib", lambda p: calls.append(p) or original(p))
    registry = Registry(folder)
    assert registry.get("stress") is registry.get("stress") and len(calls) == 1
