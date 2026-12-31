# Model cards

All models are for demonstration only. None may be used for diagnosis, hiring, teaching decisions or monitoring people.

## Face emotion, `face-1.0.0`

| | |
|---|---|
| Design | MobileNetV2, average pooling, Dense 128, Dense 7. 2.42 million parameters |
| Input | One face, 96×96 grey, raw 0-255 |
| Output | angry, disgust, fear, happy, neutral, sad, surprise |
| Training data | Not recorded. The labels match FER2013 |
| Accuracy | 49.97% on a validation set was reported earlier. **Not reproduced** |

**Defects found in the saved file**

- **It scales pixels itself.** Version 1 scaled them a second time, so every picture gave "Angry" at about 0.40.
- **Random distortion is always on.** The flip, rotation and zoom layers were saved with `training=True`. In 100 calls on one photo, the raw model answered neutral 82 times, happy 15 times and angry 3 times. MIRA skips these layers, so the same photo now always gives the same answer. The reported accuracy was probably measured with the distortion active.

**Limits.** A smiling portrait is read as neutral at 31%, with happy at 22%. Performance by age, gender and skin tone is unknown. The crop margin of 10% is a reasonable guess, because the original cropping is not known.

## Voice emotion, `voice-1.0.0`

| | |
|---|---|
| Design | StandardScaler, then an RBF support vector machine (C=10, balanced classes) |
| Input | 3 seconds at 16 kHz: 20 MFCC means and 20 standard deviations |
| Output | neutral, calm, happy, sad, angry, fearful, disgust, surprised |
| Training data | RAVDESS speech, 1,152 of 1,440 clips |
| Accuracy | 70.49% was reported earlier. **Too high: every test voice was already known to the model** |

**Why 70.49% is too high.** A support vector machine keeps some of its training clips inside itself. `training/voice_leak_check.py` matches them to RAVDESS: all 1,057 match a clip exactly, and they come from **all 24 actors**. So the test set held no new voice, and the model could score well partly by knowing the speaker.

Training the same recipe again on RAVDESS shows the size of the effect (measured on 30 December 2026 with `training/src`):

| Split | Result |
|---|---|
| By clip, as before | 72.2% accuracy on 288 clips |
| By actor, 6 folds | macro-F1 0.39 ± 0.05 |

Guessing at random among eight emotions gives about 0.12. Expect the second row for a new voice, not the first.

**A known wrong answer.** `03-01-03-01-01-01-01.wav` is a *happy* clip. The model says surprised (0.38), then sad (0.34), and gives happy far less. This is a mistake of the model, not of the code. A test records it, so it cannot be hidden by accident.

**A right answer that proves little.** `03-01-08-02-02-02-24.wav` gives surprised at 93%. It was in the training data, so it shows that the code is correct, not that the model is good.

**A defect in version 1.** The label table started at 1 while the classes start at 0, so every label was shifted by one. A surprised clip was shown as "Disgust" with 93% confidence.

**Limits.** Acted speech, two sentences, 24 North American actors. Expect lower accuracy on natural speech, other accents and laptop microphones.

## Stress level, `stress-1.0.0`

| | |
|---|---|
| Design | StandardScaler, then balanced logistic regression on 21 values |
| Input | Depression (0-35), anxiety (0-24) and stress (0-39) scores. 18 optional values |
| Output | Healthy, Mild_Stress, Moderate_Stress, Severe_Stress |
| Training data | 3,200 rows. The columns and labels match the Kaggle dataset `zara2099/multimodal-mental-health-assessment-dataset` (4,000 rows, CC0), and 3,200 is 80% of it |
| Accuracy | None recorded |

**Why this is a demonstration only**

- **The label is probably a formula.** Per point of each score, the model's coefficients are in the ratio 0.40 : 0.30 : 0.30 for depression, anxiety and stress. Replacing the other 18 values with their averages left 98% of 5,000 simulated answers the same. If the label was calculated from these scores, the model only learned that calculation. This is called target leakage.
- **The data looks synthetic.** The mean and spread of the features fit evenly spread random numbers with round limits, such as skin temperature from 32 to 37.
- **The scores are not clinical.** Their ranges do not match PHQ-9, GAD-7 or PSS, so results from those questionnaires must not be entered.

`training/stress_audit.ipynb` tests the first two points on the original data.

**Explanation.** The bars in the app are coefficient × standardised value. Together with the intercept they add up exactly to the model's score for that level.

**Ranges.** The ranges of the three scores, sleep and social engagement were provided with the project. The other 16 are estimates from the saved scaler (mean ± √3 × standard deviation).

## Face detector, `yunet-2023mar`

YuNet from the OpenCV Zoo, MIT licence, unchanged. It finds faces but does not identify people. MIRA uses a minimum score of 0.7.

## Fusion

The formula is in [ARCHITECTURE.md](ARCHITECTURE.md#fusion). It has not been validated. `training/fusion_eval.ipynb` compares it with face only, voice only, equal weights and a learned weight, on actors that neither model has heard or seen. If fusion does not win, the notebook says so.
