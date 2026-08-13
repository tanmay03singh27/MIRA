# MIRA — Multimodal Intelligent Risk Assessment

MIRA is a Streamlit research prototype that displays evidence from three independently trained models: facial emotion, audio emotion, and a questionnaire-based mental-health assessment. It is not a medical diagnostic system.

## Architecture

```
Face image -> face_service -> facial emotion
Audio      -> audio_service -> audio emotion
Questionnaire -> tabular_service -> score-based assessment
                                      |
                                  fusion_service
                         (evidence display only; not a learned model)
```

There is no paired face/audio/questionnaire training dataset in this project, so MIRA does not train, claim, or simulate a multimodal fusion model. Missing modalities are simply omitted.

## Required model exports

Place the Google Colab exports in `models/` with these exact filenames:

```
models/
  face_emotion_model_best.keras
  audio_svm_model.pkl
  audio_scaler.pkl
  tabular_logistic_model.pkl
```

If a file is absent or cannot load, MIRA shows a clear status/error and never creates a fake prediction.

## Install and run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Modalities and limitations

- Facial analysis expects the Colab-trained 96×96 grayscale Keras model. The exact normalization/tensor preprocessing export is not present, so it stays safely disabled until supplied rather than assuming a pipeline.
- Audio analysis requires the exact Colab 40-feature extraction pipeline and feature ordering. That export/code is not present in this repository, so audio prediction stays safely disabled until it is supplied; MIRA will not substitute an assumed MFCC pipeline.
- The tabular model is a **score-based mental-health assessment** based on questionnaire scores, including Depression, Anxiety, and Stress scores. It is not an independent behavioral diagnosis. If the model needs additional CSV fields, it must preserve its `feature_names_in_` metadata or be accompanied by its exact feature order.

MIRA is for research/demo use only. It does not diagnose, treat, or prevent any medical or mental-health condition and must not guide clinical decisions.
