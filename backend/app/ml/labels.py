"""Label orders. A wrong order gives confident wrong answers, so each lives here once and is tested."""

# Shared set used for fusion, in the face model's output order.
EMOTIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")

# Index = SVM class number. RAVDESS file names count from 01, the trained classes from 0.
VOICE_LABELS = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")

VOICE_TO_SHARED = {
    "neutral": "neutral",
    "calm": "neutral",  # the face model has no "calm", so its probability joins neutral
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fearful": "fear",
    "disgust": "disgust",
    "surprised": "surprise",
}

# Stress LEVEL, not emotion. Never mixed into emotion probabilities.
STRESS_LABELS = ("Healthy", "Mild_Stress", "Moderate_Stress", "Severe_Stress")


def voice_to_shared(probabilities: dict[str, float]) -> dict[str, float]:
    shared = dict.fromkeys(EMOTIONS, 0.0)
    for label, value in probabilities.items():
        shared[VOICE_TO_SHARED[label]] += value
    return shared
