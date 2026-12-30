"""Turns validated input into response models. No HTTP here, so it can be tested directly."""

import json
import logging
import time
from collections.abc import Callable
from typing import Any

from backend.app import schemas
from backend.app.config import Settings
from backend.app.errors import AppError, InferenceFailed
from backend.app.ml import face, fusion, stress, voice
from backend.app.ml.preprocess import audio, face_image
from backend.app.ml.registry import Registry

log = logging.getLogger("mira.service")
CAM_NOTE = "Shows which regions influenced the model's score. It does not show whether the prediction is right."


def _box(box: face_image.Box) -> schemas.Box:
    return schemas.Box(x=box[0], y=box[1], width=box[2], height=box[3])


def _warn(code: str, message: str) -> schemas.Warn:
    return schemas.Warn(code=code, message=message)


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _infer[T](name: str, run: Callable[[], T]) -> T:
    """Keep typed errors; log anything else in full and report it as a failed inference."""
    try:
        return run()
    except AppError:
        raise
    except Exception as exc:
        log.error("%s inference failed", name, exc_info=exc)
        raise InferenceFailed(f"The {name} model failed on this input. The cause is in the server log.") from exc


class Service:
    def __init__(self, settings: Settings, registry: Registry) -> None:
        self.settings, self.registry = settings, registry

    def warm_up(self) -> None:
        """Run each ready model once so the first real request is not the slow one."""
        import numpy as np

        self.registry.load_all()
        steps: list[tuple[str, Callable[[], Any]]] = [
            ("face", lambda: face.classify(self.registry.get("face"), np.zeros((1, 96, 96, 1), np.float32))),
            ("face", lambda: face.grad_cam(self.registry.get("face"), np.zeros((1, 96, 96, 1), np.float32), "happy")),
            ("face_detector", lambda: face_image.detect_faces(self.registry.get("face_detector")["detector"], np.zeros((240, 320, 3), np.uint8), 0.7)),
            (
                "voice",
                lambda: voice.predict_windows(
                    self.registry.get("voice"), [audio.Window(0, 1, np.random.default_rng(0).normal(0, 0.1, 48_000).astype(np.float32), False)], 48_000
                ),
            ),
            ("stress", lambda: stress.predict_stress(self.registry.get("stress"), {})),
        ]
        for name, run in steps:
            if self.registry.entries[name].status == "ready":
                try:
                    run()
                except Exception as exc:
                    log.error("Warm-up of %s failed", name, exc_info=exc)

    def _label(self, top: str, confidence: float, threshold: float | None) -> str:
        return top if confidence >= (self.settings.uncertain_threshold if threshold is None else threshold) else "uncertain"

    def _prepare_face(self, data: bytes) -> face.PreparedFace:
        self.registry.get("face")  # report a missing model before doing any work
        rgb = face_image.decode_image(data, self.settings.max_image_pixels)
        detector = self.registry.get("face_detector")
        return _infer("face detection", lambda: face.prepare(detector, rgb, self.settings.face_detection_score, self.settings.face_margin))

    def face(self, data: bytes, threshold: float | None = None) -> schemas.FacePrediction:
        started = time.perf_counter()
        prepared = self._prepare_face(data)
        probabilities = _infer("face", lambda: face.classify(self.registry.get("face"), prepared.batch))
        top = max(probabilities, key=probabilities.__getitem__)
        warnings = []
        if prepared.others:
            warnings.append(_warn("several_faces", f"{len(prepared.others) + 1} faces were found. Only the largest was analysed."))
        if prepared.face[2] < 48 or prepared.face[3] < 48:
            warnings.append(_warn("small_face", "The face is very small in this image, so the result is less reliable."))
        return schemas.FacePrediction(
            label=self._label(top, probabilities[top], threshold),
            top_label=top,
            confidence=probabilities[top],
            probabilities=probabilities,
            model_version=self.registry.version("face"),
            warnings=warnings,
            face=_box(prepared.face),
            crop=_box(prepared.crop),
            face_count=len(prepared.others) + 1,
            other_faces=[_box(b) for b in prepared.others],
            image_width=prepared.width,
            image_height=prepared.height,
            latency_ms=_ms(started),
        )

    def explain_face(self, data: bytes, label: str | None) -> schemas.FaceExplanation:
        started = time.perf_counter()
        prepared = self._prepare_face(data)
        parts = self.registry.get("face")

        def run() -> tuple[str, list[list[float]]]:
            probabilities = face.classify(parts, prepared.batch)
            target = label or max(probabilities, key=probabilities.__getitem__)
            return target, face.grad_cam(parts, prepared.batch, target)

        target, heatmap = _infer("face", run)
        return schemas.FaceExplanation(
            label=target,
            heatmap=heatmap,
            crop=_box(prepared.crop),
            note=CAM_NOTE,
            model_version=self.registry.version("face"),
            latency_ms=_ms(started),
        )

    def voice(self, data: bytes, threshold: float | None = None) -> schemas.VoicePrediction:
        started = time.perf_counter()
        parts, spec = self.registry.get("voice"), self.registry.entries["voice"].spec
        s = self.settings
        samples, rate = audio.decode_audio(data, s.min_audio_seconds, s.max_audio_seconds)
        windows = audio.split_windows(samples, rate, s.silence_rms)
        result = _infer("voice", lambda: voice.predict_windows(parts, windows, rate, spec.get("feature_set", "mfcc40"), spec.get("temperature", 1.0)))
        warnings = []
        silent = sum(w.silent for w in windows)
        if silent:
            warnings.append(_warn("silent_windows", f"{silent} silent part(s) were left out of the average."))
        if len(samples) < audio.WINDOW_SECONDS * rate:
            warnings.append(_warn("short_clip", "The model was trained on 3 seconds of speech; this clip is shorter."))
        return schemas.VoicePrediction(
            **result,
            label=self._label(result["top_label"], result["confidence"], threshold),
            model_version=self.registry.version("voice"),
            warnings=warnings,
            duration_seconds=round(len(samples) / rate, 3),
            latency_ms=_ms(started),
        )

    def stress(self, values: dict[str, float | None]) -> schemas.StressPrediction:
        started = time.perf_counter()
        parts = self.registry.get("stress")
        result = _infer("stress", lambda: stress.predict_stress(parts, values))
        warnings = [_warn("not_validated", "The training data looks synthetic, so this is a demonstration of the method only.")]
        if result["filled"]:
            warnings.append(_warn("filled_values", f"{len(result['filled'])} missing value(s) were set to the training average."))
        return schemas.StressPrediction(
            **result,
            label=result["top_label"],
            model_version=self.registry.version("stress"),
            warnings=warnings,
            latency_ms=_ms(started),
        )

    def combined(
        self,
        image: bytes | None,
        sound: bytes | None,
        scores: dict[str, float | None] | None,
        uncertain_below: float | None = None,
        disagree_above: float | None = None,
    ) -> schemas.CombinedPrediction:
        started = time.perf_counter()
        steps: dict[str, Callable[[], schemas.Prediction]] = {}
        if image is not None:
            steps["face"] = lambda: self.face(image, uncertain_below)
        if sound is not None:
            steps["voice"] = lambda: self.voice(sound, uncertain_below)
        if scores is not None:
            steps["stress"] = lambda: self.stress(scores)

        results: dict[str, Any] = {}
        errors: list[tuple[str, AppError]] = []
        for name, run in steps.items():
            try:
                results[name] = run()
            except AppError as exc:
                errors.append((name, exc))  # one bad signal must not hide the others
        if not results:
            raise errors[0][1]

        signals = {}
        if "face" in results:
            signals["face"] = results["face"].probabilities
        if "voice" in results:
            signals["voice"] = results["voice"].shared_probabilities
        s = self.settings
        fused = None
        if signals:
            fused = schemas.Fused(
                **fusion.fuse(
                    signals,
                    self.reliability(),
                    s.uncertain_threshold if uncertain_below is None else uncertain_below,
                    s.disagreement_threshold if disagree_above is None else disagree_above,
                )
            )
        return schemas.CombinedPrediction(
            emotion=fused,
            face=results.get("face"),
            voice=results.get("voice"),
            stress=results.get("stress"),
            errors=[schemas.SignalError(signal=n, code=e.code, message=e.message) for n, e in errors],
            warnings=[w for r in results.values() for w in r.warnings],
            latency_ms=_ms(started),
        )

    def metrics(self) -> list[dict[str, Any]]:
        loaded = []
        for path in sorted(self.settings.metrics_dir.glob("*.json")):
            try:
                loaded.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                log.error("Metrics file %s is unreadable", path.name, exc_info=exc)
        return loaded

    def reliability(self) -> dict[str, float] | None:
        """Held-out macro-F1 per model, but only if BOTH current versions have an honest one."""
        found = {}
        for item in self.metrics():
            model_id = item.get("model")
            if model_id in ("face", "voice") and item.get("status") == "held_out" and item.get("version") == self.registry.version(model_id):
                found[model_id] = float(item["metrics"]["macro_f1"])
        return found if len(found) == 2 else None
