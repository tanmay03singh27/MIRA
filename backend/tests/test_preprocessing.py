import io

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from backend.app.errors import AudioTooLong, AudioTooShort, InvalidAudio, InvalidImage, NoFace, SilentAudio
from backend.app.ml import face
from backend.app.ml.preprocess import audio, face_image
from backend.tests.conftest import image_bytes, noise, solid, wav_bytes

MP = 40_000_000


@pytest.fixture(scope="module")
def detector():
    import cv2

    from backend.app.config import ROOT

    return {"detector": cv2.FaceDetectorYN.create(str(ROOT / "models/face_detection_yunet_2023mar.onnx"), "", (320, 320))}


def test_model_input_is_raw_pixels():
    batch = face_image.to_model_input(np.full((200, 200, 3), 255, np.uint8))
    assert batch.shape == (1, 96, 96, 1) and batch.dtype == np.float32 and batch.max() == 255


def test_finds_the_face(detector, portrait):
    prepared = face.prepare(detector, np.asarray(portrait), 0.7, 0.1)
    x, y, w, h = prepared.face
    assert x < 225 < x + w and y < 115 < y + h  # the middle of the face in this photo
    assert prepared.crop[2] == prepared.crop[3] and not prepared.others


@pytest.mark.parametrize("picture", [solid(0), solid(128), solid(255), Image.effect_noise((400, 400), 80)], ids=["black", "gray", "white", "noise"])
def test_no_face_is_refused(detector, picture):
    with pytest.raises(NoFace):
        face.prepare(detector, np.asarray(picture.convert("RGB")), 0.7, 0.1)


def test_several_faces_largest_first(detector, portrait):
    canvas = Image.new("RGB", (900, 512))
    canvas.paste(portrait.resize((300, 300)), (0, 0))
    canvas.paste(portrait, (388, 0))
    prepared = face.prepare(detector, np.asarray(canvas), 0.7, 0.1)
    assert len(prepared.others) == 1
    assert prepared.face[0] > 388 and prepared.face[2] > prepared.others[0][2]


def test_face_that_fills_the_frame(detector, portrait):
    big = portrait.crop((165, 40, 285, 190)).resize((1200, 1500))
    assert face.prepare(detector, np.asarray(big), 0.7, 0.1).face[2] > 500


def test_exif_rotation_is_applied(detector, portrait):
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways, as phones do
    data = image_bytes(portrait.rotate(90, expand=True), "JPEG", exif=exif, quality=95)
    upright = face_image.decode_image(data, MP)
    assert np.abs(upright.astype(int) - np.asarray(portrait).astype(int)).mean() < 5


def test_crop_past_the_edge_is_padded_square():
    crop = face_image.crop_square(np.full((50, 50, 3), 9, np.uint8), (-10, -10, 80, 80))
    assert crop.shape == (80, 80, 3) and (crop == 9).all()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_offered_image_formats_decode(portrait, fmt):
    assert face_image.decode_image(image_bytes(portrait, fmt), MP).shape == (512, 512, 3)


def test_bad_images(portrait):
    good = image_bytes(portrait)
    for data in (b"not an image", good[:2000], image_bytes(portrait, "BMP")):
        with pytest.raises(InvalidImage):
            face_image.decode_image(data, MP)
    with pytest.raises(InvalidImage, match="too many pixels"):
        face_image.decode_image(good, 1000)


@pytest.mark.parametrize("fmt", ["WAV", "FLAC", "OGG", "MP3"])
def test_offered_audio_formats_decode(fmt):
    samples, rate = audio.decode_audio(wav_bytes(noise(2), fmt=fmt), 1, 60)
    assert rate == 16_000 and len(samples) / rate == pytest.approx(2, abs=0.15)


def test_audio_limits():
    with pytest.raises(AudioTooShort):
        audio.decode_audio(wav_bytes(noise(0.5)), 1, 60)
    with pytest.raises(AudioTooLong):
        audio.decode_audio(wav_bytes(noise(61)), 1, 60)
    with pytest.raises(InvalidAudio):
        audio.decode_audio(b"RIFFnot really audio", 1, 60)
    with pytest.raises(InvalidAudio):
        audio.decode_audio(wav_bytes(noise(2), fmt="AIFF"), 1, 60)
    nan = io.BytesIO()
    sf.write(nan, np.full(32_000, np.nan, np.float32), 16_000, format="WAV", subtype="FLOAT")
    with pytest.raises(InvalidAudio):
        audio.decode_audio(nan.getvalue(), 1, 60)


@pytest.mark.parametrize(("seconds", "count"), [(1, 1), (3, 1), (4.2, 1), (4.6, 2), (9, 3)])
def test_window_count(seconds, count):
    assert len(audio.split_windows(noise(seconds), 16_000, 0.001)) == count


def test_silence():
    quiet = np.zeros(48_000, np.float32)
    with pytest.raises(SilentAudio):
        audio.split_windows(quiet, 16_000, 0.001)
    windows = audio.split_windows(np.concatenate([quiet, noise(3)]), 16_000, 0.001)
    assert [w.silent for w in windows] == [True, False]
