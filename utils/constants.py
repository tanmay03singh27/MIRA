"""
constants.py
=============
Single source of truth for configuration values used across MIRA.

IMPORTANT:
- Model file paths
- Class label orderings
- Fusion weights

...all live HERE and only here, so nothing is hard-coded/duplicated
elsewhere in the codebase. If you need to change a weight, a label
order, or a model path, this is the only file you should need to touch.
"""

import os

# --------------------------------------------------------------------
# Base paths
# --------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
UPLOADS_IMAGES_DIR = os.path.join(UPLOADS_DIR, "images")
UPLOADS_AUDIO_DIR = os.path.join(UPLOADS_DIR, "audio")

# --------------------------------------------------------------------
# Model file locations
# IMPORTANT: These must match the actual trained model filenames.
# If model files are missing, services report an unavailable-model status.
# --------------------------------------------------------------------
FACE_MODEL_PATH = os.path.join(MODELS_DIR, "face_emotion_model_best.keras")
AUDIO_MODEL_PATH = os.path.join(MODELS_DIR, "audio_svm_model.pkl")
AUDIO_SCALER_PATH = os.path.join(MODELS_DIR, "audio_scaler.pkl")
TABULAR_MODEL_PATH = os.path.join(MODELS_DIR, "tabular_logistic_model.pkl")

# --------------------------------------------------------------------
# Facial emotion model configuration
# Model expects: 96x96 grayscale images, normalized to [0, 1]
# Output: 7 emotion probabilities (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise)
# Validation accuracy: 49.97%
# WARNING: This is a research model, not a diagnostic tool.
# --------------------------------------------------------------------
FACE_LABELS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise",
]

FACE_INPUT_SIZE = (96, 96)  # (height, width) — updated from training dataset requirements
FACE_COLOR_MODE = "grayscale"  # "grayscale" or "rgb"

# --------------------------------------------------------------------
# Audio emotion model configuration
# Model: SVM classifier
# Input: 40-dimensional MFCC feature vector (20 means + 20 std devs)
# Feature extraction: librosa at 16 kHz, n_mfcc=20
# Training pipeline: Extract features → Apply StandardScaler → SVM predict
# Validation accuracy: 70.49%
# WARNING: This is a research model, not a diagnostic tool.
# DO NOT modify the feature extraction pipeline — it must match training exactly.
# Source MFCC labels: 1-8 mapping (Neutral, Calm, Happy, Sad, Angry, Fear, Disgust, Surprise)
# WARNING: Audio model output emotion labels may differ from facial labels.
# Fusion layer will handle cross-modality emotion mapping.
# --------------------------------------------------------------------
AUDIO_LABELS = {
    1: "Neutral",
    2: "Calm",
    3: "Happy",
    4: "Sad",
    5: "Angry",
    6: "Fear",
    7: "Disgust",
    8: "Surprise",
}

AUDIO_SAMPLE_RATE = 16000  # Hz
AUDIO_N_MFCC = 20  # 20 mean + 20 std = 40-length feature vector

# Tabular / behavioral indicator model configuration
# Model: Logistic Regression classifier
# Input features: Depression_Score, Anxiety_Score, Stress_Score, and other available tabular features
# Output classes: Healthy, Mild_Stress, Moderate_Stress, Severe_Stress
# IMPORTANT: This is a SCORE-BASED ASSESSMENT MODEL, not an independent diagnostic tool.
# It predicts patterns based on questionnaire indicators, NOT clinical diagnosis.
# Validation accuracy: (available from model training logs)
# WARNING: This model must be described as a "screening result" or "risk assessment",
# NOT as a medical diagnosis. Do NOT claim it diagnoses depression, anxiety, or stress.
# ALL model outputs should use neutral language: "observed indicators", "screening result", etc.
# --------------------------------------------------------------------
TABULAR_LABELS = [
    "Healthy",
    "Mild_Stress",
    "Moderate_Stress",
    "Severe_Stress",
]

# Verified from the serialized tabular model (feature_names_in_).  All 21
# fields must be present and ordered exactly as the model expects.
TABULAR_REQUIRED_FEATURES = [
    "Depression_Score",
    "Anxiety_Score",
    "Stress_Score",
    "Sleep_Quality",
    "Social_Engagement",
    "Daily_App_Usage_Min",
    "Typing_Speed_WPM",
    "Session_Frequency",
    "Idle_Time_Min",
    "Facial_Emotion_Variance",
    "Eye_Blink_Rate",
    "Smile_Intensity",
    "Head_Motion_Index",
    "MFCC_Mean",
    "MFCC_Variance",
    "Pitch_Mean",
    "Speech_Rate",
    "Heart_Rate_BPM",
    "HRV_Index",
    "Skin_Temperature",
    "GSR_Level",
]

# --------------------------------------------------------------------
# Fusion weights (ALL fusion weights live here — nowhere else)
# --------------------------------------------------------------------
# These are placeholder, transparent weights for the prototype only.
# They are NOT clinically or statistically validated. Replace with
# validated weights if/when real research backing exists.
FACE_WEIGHT = 0.35
AUDIO_WEIGHT = 0.35
TABULAR_WEIGHT = 0.30

# Risk-indicator emotion -> numeric weighting used by the fusion layer
# to convert a detected emotion into a 0-1 "signal intensity" score.
# This is a transparent, editable heuristic — not a medical scale.
EMOTION_RISK_WEIGHTS = {
    "Angry": 0.7,
    "Disgust": 0.6,
    "Fear": 0.8,
    "Sad": 0.85,
    "Neutral": 0.2,
    "Calm": 0.1,
    "Happy": 0.05,
    "Surprise": 0.3,
}

# Tabular assessment classes -> risk intensity [0-1]
# Maps mental health assessment output to signal intensity for fusion.
# NOTE: These are NOT clinical severity scores. They are transparent fusion weights.
TABULAR_RISK_WEIGHTS = {
    "Healthy": 0.15,           # Low observed indicators
    "Mild_Stress": 0.45,       # Moderate observed indicators
    "Moderate_Stress": 0.70,   # Elevated observed indicators
    "Severe_Stress": 0.90,     # High observed indicators
}

# Thresholds for converting the fused score into a level label
RISK_LEVEL_THRESHOLDS = {
    "low": 0.33,
    "moderate": 0.66,
    # anything above "moderate" threshold is "high"
}

# --------------------------------------------------------------------
# Terminology (kept centralized so language stays consistent and
# non-diagnostic everywhere in the app)
# --------------------------------------------------------------------
APP_NAME = "MIRA"
APP_SUBTITLE = "Multimodal Intelligent Risk Assessment"
APP_TAGLINE = "AI-assisted multimodal screening prototype"

DISCLAIMER_TEXT = (
    "RESEARCH PROTOTYPE ONLY. This system does not provide medical diagnosis. "
    "It is not intended to assess, diagnose, treat, or prevent any medical condition. "
    "Do not rely on MIRA for any medical, mental health, or clinical decision-making. "
    "If you need mental health support, contact a licensed mental-health professional or crisis line."
)

RISK_LEVEL_LABELS = {
    "low": "Low observed risk indicator",
    "moderate": "Moderate observed risk indicator",
    "high": "High observed risk indicator",
}
