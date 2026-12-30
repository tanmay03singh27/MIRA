import math

import pytest

from backend.app.ml.fusion import MIN_CERTAINTY, certainty, fuse, js_divergence
from backend.app.ml.labels import EMOTIONS, VOICE_LABELS, voice_to_shared


def one_hot(label, top=1.0):
    rest = (1 - top) / 6
    return {e: top if e == label else rest for e in EMOTIONS}


FLAT = dict.fromkeys(EMOTIONS, 1 / 7)


def run(signals, reliability=None):
    return fuse(signals, reliability, uncertain_below=0.35, disagree_above=0.35)


def test_calm_joins_neutral_and_total_stays_one():
    voice = dict(zip(VOICE_LABELS, [0.1, 0.2, 0.05, 0.05, 0.1, 0.1, 0.1, 0.3], strict=True))
    shared = voice_to_shared(voice)
    assert shared["neutral"] == pytest.approx(0.3) and shared["surprise"] == 0.3 and shared["fear"] == 0.1
    assert tuple(shared) == EMOTIONS and sum(shared.values()) == pytest.approx(1)


def test_result_and_weights_sum_to_one():
    result = run({"face": one_hot("happy", 0.6), "voice": one_hot("sad", 0.5)})
    assert sum(result["probabilities"].values()) == pytest.approx(1)
    assert sum(s["weight"] for s in result["signals"].values()) == pytest.approx(1)
    assert result["status"] == "experimental, not yet validated" and not result["validated"]


def test_missing_signal_leaves_the_other_unchanged():
    face = one_hot("fear", 0.7)
    result = run({"face": face})
    assert result["probabilities"] == pytest.approx(face)
    assert result["single_signal"] and result["status"] == "single signal"
    assert result["disagreement"] is None and result["signals"]["face"]["weight"] == 1


def test_no_signal_is_an_error():
    with pytest.raises(ValueError):
        run({})


def test_equal_inputs_agree():
    p = one_hot("sad", 0.8)
    result = run({"face": p, "voice": dict(p)})
    assert result["probabilities"] == pytest.approx(p)
    assert result["disagreement"] == pytest.approx(0, abs=1e-12) and not result["signals_disagree"]
    assert result["signals"]["face"]["weight"] == pytest.approx(0.5)


def test_total_disagreement():
    result = run({"face": one_hot("happy"), "voice": one_hot("sad")})
    assert result["disagreement"] == pytest.approx(1) and result["signals_disagree"]
    assert result["probabilities"]["happy"] == pytest.approx(0.5)


def test_certainty_bounds():
    import numpy as np

    assert certainty(np.array(list(one_hot("happy").values()))) == pytest.approx(1)
    assert certainty(np.full(7, 1 / 7)) == MIN_CERTAINTY


def test_surer_signal_weighs_more_by_the_formula():
    result = run({"face": one_hot("happy"), "voice": FLAT})
    assert result["signals"]["face"]["weight"] == pytest.approx(1 / 1.05)
    assert result["label"] == "happy"


def test_reliability_changes_weights():
    p = one_hot("sad", 0.8)
    result = run({"face": p, "voice": dict(p)}, {"face": 0.6, "voice": 0.2})
    assert result["signals"]["face"]["weight"] == pytest.approx(0.75) and result["validated"]


def test_low_confidence_is_uncertain():
    result = run({"face": FLAT, "voice": FLAT})
    assert result["label"] == "uncertain" and result["top_label"] in EMOTIONS


def test_js_divergence_known_value_and_symmetry():
    import numpy as np

    p, q = np.array([1.0, 0.0]), np.array([0.5, 0.5])
    expected = 0.5 * math.log2(4 / 3) + 0.5 * (0.5 * math.log2(2 / 3) + 0.5 * math.log2(2))
    assert js_divergence(p, q) == pytest.approx(expected) == js_divergence(q, p)
