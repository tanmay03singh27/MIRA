"""Is the stress label more than a formula of three of its own inputs?"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from backend.app.ml.labels import STRESS_LABELS
from backend.app.ml.stress import NAMES

SCORES = NAMES[:3]
WEIGHTS = (0.4, 0.3, 0.3)


def check_columns(frame: pd.DataFrame) -> str:
    """Confirm this is the dataset the model was trained on, and return the label column."""
    missing = [n for n in NAMES if n not in frame.columns]
    if missing:
        raise ValueError(f"These model inputs are not in the file, so it is not the training dataset: {missing}")
    found = [c for c in frame.columns if c not in NAMES and set(frame[c].dropna().astype(str)) == set(STRESS_LABELS)]
    if len(found) != 1:
        raise ValueError(f"Expected one column holding exactly {STRESS_LABELS}, found {found}.")
    return found[0]


def formula_accuracy(frame: pd.DataFrame, y: np.ndarray) -> float:
    """Accuracy of three cut points on 0.4 D + 0.3 A + 0.3 S. Near 1.0 means the label IS that formula."""
    score = (frame[SCORES].to_numpy() @ np.array(WEIGHTS)).reshape(-1, 1)
    tree = DecisionTreeClassifier(max_leaf_nodes=len(STRESS_LABELS), random_state=0)
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    return float(np.mean(cross_val_predict(tree, score, y, cv=folds) == y))


def uniform_check(frame: pd.DataFrame) -> pd.DataFrame:
    """Kolmogorov-Smirnov distance to a uniform distribution. Near 0 for real measurements is suspicious."""
    from scipy.stats import kstest

    rows = [(n, float(kstest(frame[n], "uniform", args=(frame[n].min(), np.ptp(frame[n]))).statistic)) for n in NAMES]
    return pd.DataFrame(rows, columns=["feature", "distance_from_uniform"])


def without_scores(frame: pd.DataFrame, y: np.ndarray, seed: int, permutations: int = 100) -> dict:
    """Can the other 18 inputs predict the label at all? p_value above 0.05 means no better than chance."""
    x, folds = frame[NAMES[3:]], StratifiedKFold(5, shuffle=True, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    score, _, p_value = permutation_test_score(model, x, y, scoring="f1_macro", cv=folds, n_permutations=permutations, random_state=seed, n_jobs=-1)
    guess = cross_val_predict(DummyClassifier(strategy="stratified", random_state=seed), x, y, cv=folds)
    return {"macro_f1": float(score), "chance_macro_f1": float(f1_score(y, guess, average="macro")), "p_value": float(p_value)}
