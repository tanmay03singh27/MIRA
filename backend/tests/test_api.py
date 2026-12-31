import json
import tempfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import Settings
from backend.app.main import create_app
from backend.tests.conftest import HAPPY, SURPRISED, image_bytes, noise, solid, wav_bytes

API = "/api/v1"
SCORES = {"Depression_Score": 10, "Anxiety_Score": 8, "Stress_Score": 12}
COMMON = {"label", "probabilities", "confidence", "model_version", "warnings", "latency_ms"}


def face(client, data, **form):
    return client.post(f"{API}/predict/face", files={"image": ("x.png", data)}, data=form)


def voice(client, data, name="x.wav"):
    return client.post(f"{API}/predict/voice", files={"audio": (name, data)})


def is_error(response, status, code):
    body = response.json()
    assert response.status_code == status, body
    assert set(body) == {"code", "message"} and body["code"] == code and body["message"]
    return True


def test_health_and_models(client):
    health = client.get(f"{API}/health").json()
    assert health["status"] == "ok" and {m["id"] for m in health["models"]} == {"face", "voice", "stress", "face_detector"}
    info = client.get(f"{API}/models").json()
    assert len(info["stress_features"]) == 21
    assert {m["status"] for m in info["metrics"]} == {"reported_not_reproduced"}


def test_face(client, portrait):
    body = face(client, image_bytes(portrait)).json()
    assert set(body) >= COMMON | {"face", "crop", "face_count"}
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-4) and body["face_count"] == 1


def test_face_threshold_gives_uncertain(client, portrait):
    body = face(client, image_bytes(portrait), uncertain_threshold=1).json()
    assert body["label"] == "uncertain" and body["top_label"] != "uncertain"
    is_error(face(client, image_bytes(portrait), uncertain_threshold=2), 422, "invalid_input")


def test_no_face_never_gives_an_emotion(client):
    assert is_error(face(client, image_bytes(solid(128))), 422, "no_face")


def test_several_faces_warn(client, portrait):
    canvas = Image.new("RGB", (1024, 512))
    canvas.paste(portrait, (0, 0))
    canvas.paste(portrait, (512, 0))
    body = face(client, image_bytes(canvas)).json()
    assert body["face_count"] == 2 and body["warnings"][0]["code"] == "several_faces"


def test_image_content_is_checked_not_the_extension(client):
    is_error(face(client, b"hello, I am text called x.png"), 422, "invalid_image")
    is_error(face(client, b""), 422, "invalid_input")


def test_oversized_uploads(client):
    is_error(face(client, b"0" * (5 * 1024 * 1024 + 1)), 413, "too_large")
    is_error(voice(client, b"0" * (10 * 1024 * 1024 + 1)), 413, "too_large")
    is_error(voice(client, b"0" * (16 * 1024 * 1024)), 413, "too_large")  # refused before it is read


def test_voice_timeline(client):
    body = voice(client, wav_bytes(noise(7))).json()
    assert set(body) >= COMMON and len(body["probabilities"]) == 8 and len(body["shared_probabilities"]) == 7
    assert [(w["start"], w["end"]) for w in body["windows"]] == [(0, 3), (3, 6)]


def test_voice_surprised_clip(client):
    body = voice(client, SURPRISED.read_bytes()).json()
    assert body["label"] == "surprised" and body["confidence"] == pytest.approx(0.93, abs=0.01)


def test_voice_errors(client):
    is_error(voice(client, wav_bytes(noise(3) * 0)), 422, "silent_audio")
    is_error(voice(client, wav_bytes(noise(0.4))), 422, "audio_too_short")
    is_error(voice(client, wav_bytes(noise(61))), 422, "audio_too_long")
    is_error(voice(client, SURPRISED.read_bytes()[:20]), 422, "invalid_audio")


def test_uploads_leave_no_files_behind(client, tmp_path, monkeypatch):
    """Bug 7: v1 kept every recording under the user's file name."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    data = wav_bytes(noise(20, 48_000), 48_000)  # large enough for the server to spool to a temp file
    assert voice(client, data, "my_private_name.wav").status_code == 200
    is_error(voice(client, b"x" * 2_000_000, "my_private_name.wav"), 422, "invalid_audio")
    assert list(tmp_path.rglob("*")) == []


def test_stress(client):
    body = client.post(f"{API}/predict/stress", json=SCORES).json()
    assert set(body) >= COMMON and len(body["filled"]) == 18 and len(body["contributions"]) == 21


@pytest.mark.parametrize(
    "change",
    [{"Depression_Score": 36}, {"Anxiety_Score": -1}, {"Stress_Score": None}, {"Sleep_Quality": 0}, {"Typo": 1}, {"Stress_Score": "abc"}],
)
def test_stress_rejects_bad_values(client, change):
    """Bug 5: v1 accepted scores far outside the training range."""
    response = client.post(f"{API}/predict/stress", json=SCORES | change)
    is_error(response, 422, "invalid_input")
    assert next(iter(change)) in response.json()["message"]


def test_combined_keeps_stress_out_of_the_emotion(client, portrait):
    files = {"image": ("a.png", image_bytes(portrait)), "audio": ("a.wav", HAPPY.read_bytes())}
    without = client.post(f"{API}/predict/combined", files=files).json()
    severe = json.dumps({"Depression_Score": 35, "Anxiety_Score": 24, "Stress_Score": 39})
    combined = client.post(f"{API}/predict/combined", files=files, data={"stress": severe}).json()
    assert combined["stress"]["label"] == "Severe_Stress"
    assert combined["emotion"]["probabilities"] == pytest.approx(without["emotion"]["probabilities"], abs=1e-5)
    assert set(combined["emotion"]["signals"]) == {"face", "voice"}
    assert combined["emotion"]["status"] == "experimental, not yet validated"


def test_combined_survives_one_bad_signal(client):
    files = {"image": ("a.png", image_bytes(solid(0))), "audio": ("a.wav", HAPPY.read_bytes())}
    body = client.post(f"{API}/predict/combined", files=files).json()
    assert body["face"] is None and body["emotion"]["single_signal"]
    assert body["errors"][0]["signal"] == "face" and body["errors"][0]["code"] == "no_face"


def test_combined_edges(client):
    only_stress = client.post(f"{API}/predict/combined", data={"stress": json.dumps(SCORES)}).json()
    assert only_stress["emotion"] is None and only_stress["stress"]
    is_error(client.post(f"{API}/predict/combined", data={"uncertain_threshold": "0.5"}), 422, "invalid_input")
    is_error(client.post(f"{API}/predict/combined", data={"stress": "{oops"}), 422, "invalid_input")
    is_error(client.post(f"{API}/predict/combined", files={"image": ("a.png", image_bytes(solid(0)))}), 422, "no_face")


def test_explain_face(client, portrait):
    body = client.post(f"{API}/explain/face", files={"image": ("a.png", image_bytes(portrait))}, data={"label": "sad"}).json()
    assert body["label"] == "sad" and len(body["heatmap"]) == 3 and "does not show whether" in body["note"]


def test_unknown_api_path_and_headers(client):
    response = client.get(f"{API}/nope")
    assert is_error(response, 404, "not_found")
    assert "default-src 'self'" in response.headers["content-security-policy"]


def test_rate_limit_and_missing_models(tmp_path):
    """The app starts and stays usable with no models at all."""
    from backend.app.config import ROOT

    (tmp_path / "manifest.json").write_bytes((ROOT / "models/manifest.json").read_bytes())
    with TestClient(create_app(Settings(models_dir=tmp_path, rate_limit_per_minute=2))) as empty:
        assert empty.get(f"{API}/health").json()["status"] == "degraded"
        is_error(face(empty, image_bytes(solid(0))), 503, "model_unavailable")
        is_error(voice(empty, b"x"), 503, "model_unavailable")
        limited = voice(empty, b"x")
        assert is_error(limited, 429, "rate_limited") and limited.headers["retry-after"]
        assert empty.get(f"{API}/health").status_code == 200
