# Training and evaluation

The app works without any of this. These notebooks replace unverified numbers with honest ones, and replace a model only if the new one wins on the same held-out test.

| Order | Notebook | Colab runtime | Download |
|---|---|---|---|
| 1 | `stress_audit.ipynb` | CPU | 1.2 GB |
| 2 | `voice_train.ipynb` | GPU helps with one section | 0.2 GB, plus CREMA-D |
| 3 | `face_train.ipynb` | GPU needed | 0.1 GB |
| 4 | `fusion_eval.ipynb` | CPU | 4.5 GB |

Run `fusion_eval` last, after the new voice model is on GitHub. It needs a voice model that has never heard the test actors.

## One-time setup

1. Sign in at [kaggle.com](https://www.kaggle.com), then open Settings > API and create a token. It gives you a user name and a key.
2. For the face notebook, accept the rules on the [FER2013 competition page](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/rules).

RAVDESS, CREMA-D and FER+ need no account.

## Each run

1. Open [colab.research.google.com](https://colab.research.google.com), choose **GitHub**, enter `tanmay03singh27/MIRA` and pick the notebook.
2. For the two notebooks that use Kaggle (`face_train`, `stress_audit`), click the key icon on the left. Add `KAGGLE_USERNAME` and `KAGGLE_KEY`, and allow notebook access.
3. Set the runtime from the table under Runtime > Change runtime type.
4. Run the first cell, then choose **Runtime > Restart session**. Run the remaining cells in order.
5. The last cell downloads a zip file, such as `voice.zip`.

## Bring the results back

In PowerShell, in the MIRA folder:

```powershell
Expand-Archive "$HOME\Downloads\voice.zip" -DestinationPath . -Force
git status
.venv\Scripts\python -m pytest
```

The zip has the same folders as the repository: `models`, `artifacts/metrics` and `docs/cards`. Bring back one zip at a time and commit it before the next run, because each contains a full copy of `manifest.json`.

If a model was replaced:

- `backend/tests/test_models.py` contains exact answers of the old model, so those tests will fail. Check the new answers and update them.
- Delete the old model file from `models/`.
- Update the results table in the main README.

After `fusion_eval`, copy the two thresholds it prints into `backend/app/config.py`.

## Rules the code follows

- **Split by actor.** No RAVDESS actor is in more than one of training, validation and test.
- **Test once.** Choices are made on validation data. The test set is used in one place, at the end.
- **Same code as the app.** Voice features and face detection are imported from `backend/app`.
- **No random layers inside a saved model.** Augmentation runs in the data pipeline.
- **Calibration on validation data.** One temperature per model, which changes confidence but never the top label.

`voice_leak_check.py` shows which actors the shipped voice model has already heard. It needs only the unzipped RAVDESS audio.

Settings are in `configs/`, shared code in `src/`. `tests/` checks the code on made-up inputs, and no number from there is reported anywhere.
