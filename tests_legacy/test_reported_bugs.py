"""Each test states the CORRECT behaviour, so it fails on the original Streamlit code.

Kept in history as the "red" half of red/green. The permanent versions live in
backend/tests/ and exercise the rewritten code.
"""
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services import audio_service, face_service, tabular_service  # noqa: E402
from utils import constants, preprocessing  # noqa: E402

AUDIO = ROOT / "uploads" / "audio"


def solid(value):
    return Image.fromarray(np.full((200, 200), value, dtype=np.uint8))


def test_bug1_black_and_white_images_differ():
    black = face_service.predict_face(solid(0))
    white = face_service.predict_face(solid(255))
    print("black", black["emotion"], round(black["confidence"], 3), "| white", white["emotion"], round(white["confidence"], 3))
    assert (black["emotion"], white["emotion"]) == ("Angry", "Happy")


def test_bug2_surprised_clip():
    result = audio_service.predict_audio(str(AUDIO / "03-01-08-02-02-02-24.wav"))
    print(result["emotion"], result["probabilities"])
    assert result["emotion"] == "Surprise"


def test_bug3_no_face_gives_no_emotion():
    assert "emotion" not in face_service.predict_face(solid(128))


def test_bug4_three_scores_are_enough():
    result = tabular_service.predict_tabular({"Depression_Score": 10, "Anxiety_Score": 8, "Stress_Score": 12})
    assert "error" not in result, result


def test_bug5_slider_ranges_and_scale_names():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    wrong = re.findall(r"PHQ-9|GAD-7|PSS|0, 42|0, 56", source)
    assert not wrong, wrong


def test_bug5_out_of_range_rejected():
    data = dict.fromkeys(constants.TABULAR_REQUIRED_FEATURES, 1.0) | {"Depression_Score": 9999}
    assert "error" in tabular_service.predict_tabular(data)


def test_bug6_contradictions_and_unused_weights():
    problems = [n for n in ("FACE_WEIGHT", "AUDIO_WEIGHT", "TABULAR_WEIGHT", "EMOTION_RISK_WEIGHTS") if hasattr(constants, n)]
    texts = {p: (ROOT / p).read_text(encoding="utf-8") for p in ("utils/constants.py", "services/tabular_service.py", "README.md")}
    for path, phrase in (("utils/constants.py", "normalized to [0, 1]"), ("services/tabular_service.py", "18-field"),
                         ("README.md", "is not present in this repository")):
        if phrase in texts[path]:
            problems.append(f"{path}: {phrase}")
    assert not problems, problems


def test_bug7_upload_not_left_under_user_filename(tmp_path):
    preprocessing.save_temp_audio(b"private", "my_name.wav", str(tmp_path))
    assert not (tmp_path / "my_name.wav").exists()


def test_bug8_failed_load_is_retried_and_cause_is_kept(tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    path.write_bytes(b"not a pickle")
    monkeypatch.setattr(tabular_service, "TABULAR_MODEL_PATH", str(path))
    monkeypatch.setattr(tabular_service, "_cache", {"attempted": False, "model": None, "error": None})
    assert tabular_service.load_tabular_model() is None
    shutil.copy(constants.TABULAR_MODEL_PATH, path)
    assert tabular_service.load_tabular_model() is not None, "still failed after the file was repaired"
