"""Audio bytes -> 3 s windows -> the 40 MFCC features the SVM was trained on. Nothing touches disk."""

import io
from dataclasses import dataclass

import librosa
import numpy as np
import soundfile as sf

from backend.app.errors import AudioTooLong, AudioTooShort, InvalidAudio, SilentAudio

SAMPLE_RATE = 16_000
WINDOW_SECONDS = 3.0
# A tail shorter than half a window is dropped: the model only ever saw 3 s of audio.
MIN_TAIL_SECONDS = 1.5
FORMATS = {"WAV", "WAVEX", "FLAC", "OGG", "MP3"}


@dataclass
class Window:
    start: float
    end: float
    samples: np.ndarray
    silent: bool


def decode_audio(data: bytes, min_seconds: float, max_seconds: float) -> tuple[np.ndarray, int]:
    """Mono samples at the file's own rate, read from memory by libsndfile (bundled, no ffmpeg needed)."""
    try:
        with sf.SoundFile(io.BytesIO(data)) as source:
            if source.format not in FORMATS:
                raise InvalidAudio("Unsupported audio format. Use WAV, MP3, FLAC or OGG.")
            if source.channels > 8 or not 8_000 <= source.samplerate <= 192_000:
                raise InvalidAudio("Unsupported channel count or sample rate.")
            rate = source.samplerate
            # Read one frame past the limit, so a false length in the header cannot matter.
            samples = source.read(int(max_seconds * rate) + 1, dtype="float32", always_2d=True).mean(axis=1)
    except (sf.LibsndfileError, RuntimeError, ValueError, TypeError) as exc:
        raise InvalidAudio("This file is not readable WAV, MP3, FLAC or OGG audio.") from exc
    if len(samples) > max_seconds * rate:
        raise AudioTooLong(f"The clip is longer than {max_seconds:g} seconds.")
    if len(samples) < min_seconds * rate:
        raise AudioTooShort(f"The clip is shorter than {min_seconds:g} second.")
    if not np.isfinite(samples).all():
        raise InvalidAudio("The audio contains invalid samples.")
    return samples, rate


def split_windows(samples: np.ndarray, rate: int, silence_rms: float) -> list[Window]:
    size = int(WINDOW_SECONDS * rate)
    windows = []
    for start in range(0, len(samples), size):
        part = samples[start : start + size]
        if start and len(part) < MIN_TAIL_SECONDS * rate:
            break
        silent = float(np.sqrt(np.mean(part**2))) < silence_rms
        windows.append(Window(start / rate, (start + len(part)) / rate, part, silent))
    if all(w.silent for w in windows):
        raise SilentAudio("No sound was detected in this clip.")
    return windows


def extract_features(samples: np.ndarray, rate: int) -> np.ndarray:
    """20 MFCC means then 20 standard deviations.

    For the first window this equals librosa.load(sr=16000, duration=3) + mfcc, the training recipe.
    """
    audio = librosa.resample(samples, orig_sr=rate, target_sr=SAMPLE_RATE) if rate != SAMPLE_RATE else samples
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=20)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
