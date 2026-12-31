"""Shared by all notebooks: configs, seeds, metrics, calibration, and exporting into the app's layout."""

import hashlib
import json
import random
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str) -> dict:
    return yaml.safe_load((ROOT / "training/configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def fit_temperature(probabilities: np.ndarray, y: np.ndarray) -> float:
    """The temperature with the lowest log loss. Use VALIDATION data only."""
    from backend.app.ml.voice import apply_temperature

    def loss(log_t: float) -> float:
        p = apply_temperature(probabilities, float(np.exp(log_t)))
        return -float(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())

    return float(np.exp(minimize_scalar(loss, bounds=(np.log(0.05), np.log(20)), method="bounded").x))


def calibration_error(probabilities: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the average gap between confidence and accuracy."""
    confidence, right = probabilities.max(axis=1), probabilities.argmax(axis=1) == y
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(np.mean(which == b) * abs(confidence[which == b].mean() - right[which == b].mean()) for b in np.unique(which)))


def evaluate(y: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> dict:
    """Everything the Model performance screen shows. `y` holds class indices."""
    predicted, index = probabilities.argmax(axis=1), list(range(len(labels)))
    report = classification_report(y, predicted, labels=index, target_names=labels, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro", labels=sorted(set(y)), zero_division=0),
        "weighted_f1": f1_score(y, predicted, average="weighted", zero_division=0),
        "ece": calibration_error(probabilities, y),
    }
    if set(y) == set(index):
        metrics["roc_auc"] = roc_auc_score(y, probabilities / probabilities.sum(axis=1, keepdims=True), multi_class="ovr", average="macro", labels=index)
    return {
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "per_class": {
            label: {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "confusion_matrix": {"labels": labels, "matrix": confusion_matrix(y, predicted, labels=index).tolist()},
    }


def should_replace(new_macro_f1: float, current_macro_f1: float) -> bool:
    """Both numbers must come from the same held-out test."""
    return new_macro_f1 > current_macro_f1


class Export:
    """Collects results in a folder laid out like the repository, ready to unzip over it."""

    def __init__(self, run: str) -> None:
        self.dir = ROOT / "training/runs" / run
        shutil.rmtree(self.dir, ignore_errors=True)
        for folder in ("models", "artifacts/metrics", "docs/cards"):
            (self.dir / folder).mkdir(parents=True)

    def metrics(self, name: str, model: str, version: str, result: dict, dataset: str, split: str, notes: list[str], curves: list[dict] | None = None) -> None:
        body = {
            "model": model,
            "version": version,
            "status": "held_out",
            "dataset": dataset,
            "split": split,
            "source": f"training notebook, run {date.today().isoformat()}",
            "notes": notes,
            **result,
        }
        if curves:
            body["curves"] = curves
        (self.dir / "artifacts/metrics" / f"{name}.json").write_text(json.dumps(body, indent=2), encoding="utf-8")

    def card(self, name: str, title: str, facts: dict[str, str], result: dict, limits: list[str]) -> None:
        lines = [f"# {title}", "", *[f"- **{k}:** {v}" for k, v in facts.items()], "", "## Held-out results", ""]
        lines += ["| Metric | Value |", "|---|---|", *[f"| {k} | {v} |" for k, v in result["metrics"].items()]]
        lines += ["", "## Limits", "", *[f"- {limit}" for limit in limits], ""]
        (self.dir / "docs/cards" / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")

    def manifest(self, model_id: str, version: str, files: dict[str, str], **changes) -> None:
        """`files` maps a role ("model", "scaler") to a file name already saved in <run>/models."""
        manifest = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))
        entry = next(m for m in manifest["models"] if m["id"] == model_id)
        entry.update(version=version, **changes)
        for item in entry["files"]:
            path = self.dir / "models" / files[item["role"]]
            item.update(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (self.dir / "models/manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def zip(self) -> Path:
        return Path(shutil.make_archive(str(self.dir), "zip", self.dir))
