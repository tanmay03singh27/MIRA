"""Stress level from questionnaire scores: StandardScaler + LogisticRegression.

The training label was almost certainly calculated from the three scores (see docs/MODEL_CARDS.md),
so this demonstrates explainable tabular inference. It is not an independent finding about anyone.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from backend.app.ml.labels import STRESS_LABELS


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    low: float
    high: float
    unit: str = ""
    required: bool = False


# Order must equal the model's feature_names_in_ (tested). The first five ranges were supplied by the
# project author; the rest are estimated from the scaler as mean +/- sqrt(3) * std, which is exact for
# uniformly distributed data. The original training file is not in the repository.
FEATURES = (
    Feature("Depression_Score", "Depression score", 0, 35, required=True),
    Feature("Anxiety_Score", "Anxiety score", 0, 24, required=True),
    Feature("Stress_Score", "Stress score", 0, 39, required=True),
    Feature("Sleep_Quality", "Sleep quality", 1, 5),
    Feature("Social_Engagement", "Social engagement", 1, 5),
    Feature("Daily_App_Usage_Min", "Daily app usage", 20, 480, "min"),
    Feature("Typing_Speed_WPM", "Typing speed", 18, 88, "wpm"),
    Feature("Session_Frequency", "Sessions per day", 1, 19),
    Feature("Idle_Time_Min", "Idle time", 5, 180, "min"),
    Feature("Facial_Emotion_Variance", "Facial emotion variance", 0.1, 1),
    Feature("Eye_Blink_Rate", "Eye blink rate", 9, 34, "/min"),
    Feature("Smile_Intensity", "Smile intensity", 0, 1),
    Feature("Head_Motion_Index", "Head motion index", 0, 1),
    Feature("MFCC_Mean", "MFCC mean", -50, 50),
    Feature("MFCC_Variance", "MFCC variance", 1, 30),
    Feature("Pitch_Mean", "Mean pitch", 80, 300, "Hz"),
    Feature("Speech_Rate", "Speech rate", 2, 6, "words/s"),
    Feature("Heart_Rate_BPM", "Heart rate", 54, 119, "bpm"),
    Feature("HRV_Index", "Heart rate variability", 10, 100),
    Feature("Skin_Temperature", "Skin temperature", 32, 37, "°C"),
    Feature("GSR_Level", "Skin conductance", 0, 5),
)
NAMES = [f.name for f in FEATURES]


def predict_stress(parts: dict[str, Any], values: dict[str, float | None]) -> dict[str, Any]:
    pipeline = parts["pipeline"]
    scaler, model = pipeline.named_steps["scaler"], pipeline.named_steps["model"]
    if list(pipeline.feature_names_in_) != NAMES or tuple(model.classes_) != STRESS_LABELS:
        raise ValueError("The stress model's features or classes differ from the feature table.")

    means = dict(zip(NAMES, scaler.mean_, strict=True))
    filled = [n for n in NAMES if values.get(n) is None]
    row = {n: float(means[n]) if n in filled else float(values[n]) for n in NAMES}  # type: ignore[arg-type]

    frame = pd.DataFrame([row], columns=NAMES)
    probabilities = pipeline.predict_proba(frame)[0]
    top = int(np.argmax(probabilities))
    # Exact, not approximate: these contributions plus the intercept ARE the class's score.
    # A filled value sits at the training mean, so its contribution is 0.
    parts_of_score = model.coef_[top] * scaler.transform(frame)[0]
    contributions = [{"feature": n, "value": row[n], "filled": n in filled, "contribution": float(c)} for n, c in zip(NAMES, parts_of_score, strict=True)]
    return {
        "top_label": STRESS_LABELS[top],
        "confidence": float(probabilities[top]),
        "probabilities": dict(zip(STRESS_LABELS, map(float, probabilities), strict=True)),
        "contributions": sorted(contributions, key=lambda c: abs(c["contribution"]), reverse=True),
        "intercept": float(model.intercept_[top]),
        "filled": [{"feature": n, "value": row[n]} for n in filled],
    }
