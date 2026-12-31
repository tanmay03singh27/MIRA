"""Request and response shapes. The frontend's types mirror this file."""

from typing import Any

from pydantic import BaseModel, ConfigDict, create_model
from pydantic import Field as F

from backend.app.ml.stress import FEATURES


class Schema(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class ErrorBody(Schema):
    code: str
    message: str


class Warn(Schema):
    code: str
    message: str


class Box(Schema):
    x: int
    y: int
    width: int
    height: int


class Prediction(Schema):
    label: str  # "uncertain" when the top probability is below the threshold
    top_label: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str
    warnings: list[Warn]
    latency_ms: float


class FacePrediction(Prediction):
    face: Box
    crop: Box
    face_count: int
    other_faces: list[Box]
    image_width: int
    image_height: int


class VoiceWindow(Schema):
    start: float
    end: float
    silent: bool
    probabilities: dict[str, float] | None  # seven shared emotions; None for a silent window


class VoicePrediction(Prediction):
    shared_probabilities: dict[str, float]
    duration_seconds: float
    windows: list[VoiceWindow]


class Contribution(Schema):
    feature: str
    value: float
    filled: bool
    contribution: float


class Filled(Schema):
    feature: str
    value: float


class StressPrediction(Prediction):
    contributions: list[Contribution]
    intercept: float
    filled: list[Filled]


class Signal(Schema):
    weight: float
    reliability: float
    certainty: float


class Fused(Schema):
    label: str
    top_label: str
    confidence: float
    probabilities: dict[str, float]
    signals: dict[str, Signal]
    single_signal: bool
    disagreement: float | None
    signals_disagree: bool
    validated: bool
    status: str


class SignalError(ErrorBody):
    signal: str


class CombinedPrediction(Schema):
    emotion: Fused | None
    face: FacePrediction | None
    voice: VoicePrediction | None
    stress: StressPrediction | None
    errors: list[SignalError]
    warnings: list[Warn]
    latency_ms: float


class FaceExplanation(Schema):
    label: str
    heatmap: list[list[float]]
    crop: Box
    note: str
    model_version: str
    latency_ms: float


class ModelStatus(Schema):
    id: str
    name: str
    version: str
    status: str
    message: str


class Health(Schema):
    status: str
    models: list[ModelStatus]


class ModelsInfo(Schema):
    models: list[dict[str, Any]]
    metrics: list[dict[str, Any]]
    stress_features: list[dict[str, Any]]
    limits: dict[str, float]
    thresholds: dict[str, float]


# Built from the one feature table, so the form, the validation and the model cannot drift apart.
StressInput: type[BaseModel] = create_model(  # type: ignore[call-overload]
    "StressInput",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    **{f.name: ((float, F(ge=f.low, le=f.high)) if f.required else (float | None, F(default=None, ge=f.low, le=f.high))) for f in FEATURES},
)
