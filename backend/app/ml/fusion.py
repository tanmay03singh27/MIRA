"""Late fusion of the two EMOTION signals. Stress level is a different quantity and never enters here.

P(y) = sum_m w_m * P_m(y),  w_m = r_m * c_m / sum_k r_k * c_k
r_m: held-out macro-F1 of the model.  c_m: 1 - H(P_m) / log(7), floored at 0.05.
"""

from typing import Any

import numpy as np

from backend.app.ml.labels import EMOTIONS

MIN_CERTAINTY = 0.05


def certainty(p: np.ndarray) -> float:
    """1 for a one-hot distribution, 0.05 (the floor) for a flat one."""
    positive = p[p > 0]
    entropy = -float(np.sum(positive * np.log(positive)))
    return max(MIN_CERTAINTY, 1.0 - entropy / float(np.log(len(p))))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits: 0 = identical, 1 = no overlap."""
    middle = (p + q) / 2

    def kl(a: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / middle[mask])))

    return float(np.clip((kl(p) + kl(q)) / 2, 0.0, 1.0))


def fuse(
    signals: dict[str, dict[str, float]],
    reliability: dict[str, float] | None,
    uncertain_below: float,
    disagree_above: float,
) -> dict[str, Any]:
    """`signals` maps "face"/"voice" to probabilities over EMOTIONS; leave a missing one out."""
    if not signals:
        raise ValueError("Fusion needs at least one emotion signal.")
    vectors = {}
    for name, probabilities in signals.items():
        vector = np.array([probabilities[e] for e in EMOTIONS], dtype=float)
        vectors[name] = vector / vector.sum()

    r = {name: reliability[name] if reliability else 1.0 for name in vectors}
    c = {name: certainty(v) for name, v in vectors.items()}
    total = sum(r[n] * c[n] for n in vectors)
    weights = {n: r[n] * c[n] / total for n in vectors}
    fused = np.sum([weights[n] * vectors[n] for n in vectors], axis=0)

    single = len(vectors) == 1
    disagreement = None if single else js_divergence(*vectors.values())
    top = int(np.argmax(fused))
    confidence = float(fused[top])
    if single:
        status = "single signal"
    else:
        status = "weights from held-out scores" if reliability else "experimental, not yet validated"
    return {
        "label": EMOTIONS[top] if confidence >= uncertain_below else "uncertain",
        "top_label": EMOTIONS[top],
        "confidence": confidence,
        "probabilities": dict(zip(EMOTIONS, map(float, fused), strict=True)),
        "signals": {n: {"weight": weights[n], "reliability": r[n], "certainty": c[n]} for n in vectors},
        "single_signal": single,
        "disagreement": disagreement,
        "signals_disagree": disagreement is not None and disagreement > disagree_above,
        "validated": reliability is not None,
        "status": status,
    }
