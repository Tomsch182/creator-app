"""Speech-to-text with word-level timestamps (faster-whisper, runs locally on CPU)."""
from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    words: list[Word]


def has_audio(video: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    ).stdout.strip()
    return bool(out)


def extract_audio(video: Path, wav: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(wav)],
        check=True,
    )


def load_wav(wav: Path):
    """16 kHz mono 16-bit WAV (as written by extract_audio) -> float32 samples in [-1, 1]."""
    import wave

    import numpy as np

    with wave.open(str(wav), "rb") as w:
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe(video: Path, workdir: Path, model_size: str = "small", language: str | None = None,
               on_progress=None) -> list[Segment]:
    """on_progress(fraction) is called as the speech is worked through (0..1)."""
    cache = workdir / "transcript.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
        return [Segment(**{**s, "words": [Word(**w) for w in s["words"]]}) for s in raw]

    wav = workdir / "audio.wav"
    if not has_audio(video):  # e.g. a screen recording or a clip exported without sound
        cache.write_text("[]")
        return []
    extract_audio(video, wav)

    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    # Pass the samples, not the path: faster-whisper's own decoder (PyAV) breaks with av>=19.
    segs, info = model.transcribe(load_wav(wav), language=language, word_timestamps=True, vad_filter=True)
    out: list[Segment] = []
    total = getattr(info, "duration", 0) or 0
    for i, s in enumerate(segs):
        if on_progress and total:
            on_progress(min(s.end / total, 1.0))
        words = [Word(w.start, w.end, w.word.strip()) for w in (s.words or [])]
        out.append(Segment(i, s.start, s.end, s.text.strip(), words))
    cache.write_text(json.dumps([asdict(s) for s in out], indent=1))
    return out
