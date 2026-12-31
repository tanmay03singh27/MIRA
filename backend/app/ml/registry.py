"""Checks each model file's SHA-256, loads it once and reports its status.

The hash is checked BEFORE loading because unpickling an untrusted .pkl can run any code.
"""

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.app.errors import ModelUnavailable

log = logging.getLogger("mira.registry")
RETRY_SECONDS = 30.0


def _load_keras(path: Path) -> Any:
    import keras

    return keras.models.load_model(path, compile=False)


def _load_joblib(path: Path) -> Any:
    import joblib

    return joblib.load(path)


def _load_yunet(path: Path) -> Any:
    import cv2

    return cv2.FaceDetectorYN.create(str(path), "", (320, 320))


LOADERS: dict[str, Callable[[Path], Any]] = {"keras": _load_keras, "joblib": _load_joblib, "yunet": _load_yunet}


@dataclass
class Entry:
    spec: dict[str, Any]
    parts: dict[str, Any] | None = None
    status: str = "not_loaded"  # ready | missing | hash_mismatch | load_failed
    message: str = ""
    failed_signature: tuple = ()
    failed_at: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


class Registry:
    def __init__(self, models_dir: Path) -> None:
        self.dir = models_dir
        manifest = json.loads((models_dir / "manifest.json").read_text(encoding="utf-8"))
        self.entries = {spec["id"]: Entry(spec) for spec in manifest["models"]}

    def _signature(self, entry: Entry) -> tuple:
        paths = [self.dir / f["file"] for f in entry.spec["files"]]
        return tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else None for p in paths)

    def _fail(self, entry: Entry, status: str, message: str) -> None:
        entry.status, entry.message = status, message
        entry.failed_signature, entry.failed_at = self._signature(entry), time.monotonic()
        log.error("Model %s: %s", entry.spec["id"], message)

    def _load(self, entry: Entry) -> None:
        parts = {}
        for item in entry.spec["files"]:
            path = self.dir / item["file"]
            if not path.is_file():
                return self._fail(entry, "missing", f"{item['file']} is not in the models folder.")
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                return self._fail(entry, "hash_mismatch", f"{item['file']} does not match the hash in manifest.json, so it was not loaded.")
            try:
                parts[item["role"]] = LOADERS[item["loader"]](path)
            except Exception as exc:  # any library error: logged in full, reported as a status
                log.error("Loading %s failed", item["file"], exc_info=exc)
                return self._fail(entry, "load_failed", f"{item['file']} could not be loaded ({type(exc).__name__}). Check the installed package versions.")
        entry.parts, entry.status, entry.message = parts, "ready", ""

    def get(self, model_id: str) -> dict[str, Any]:
        """Return the loaded parts. A failure is retried when the file changes, or after 30 s."""
        entry = self.entries[model_id]
        if entry.parts is None:
            with entry.lock:
                stale = self._signature(entry) != entry.failed_signature or time.monotonic() - entry.failed_at > RETRY_SECONDS
                if entry.parts is None and (entry.status == "not_loaded" or stale):
                    self._load(entry)
        if entry.parts is None:
            raise ModelUnavailable(f"The {entry.spec['name']} is unavailable: {entry.message}")
        return entry.parts

    def version(self, model_id: str) -> str:
        return self.entries[model_id].spec["version"]

    def load_all(self) -> None:
        for model_id in self.entries:
            try:
                self.get(model_id)
            except ModelUnavailable:
                pass  # already logged; the rest of the app stays usable

    def statuses(self) -> list[dict[str, str]]:
        return [{"id": i, "name": e.spec["name"], "version": e.spec["version"], "status": e.status, "message": e.message} for i, e in self.entries.items()]
