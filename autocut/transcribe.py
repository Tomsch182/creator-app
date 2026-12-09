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


def extract_audio(video: Path, wav: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)],
        check=True,
    )


def transcribe(video: Path, workdir: Path, model_size: str = "small", language: str | None = None) -> list[Segment]:
    cache = workdir / "transcript.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
        return [Segment(**{**s, "words": [Word(**w) for w in s["words"]]}) for s in raw]

    from faster_whisper import WhisperModel

    wav = workdir / "audio.wav"
    extract_audio(video, wav)
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segs, _info = model.transcribe(str(wav), language=language, word_timestamps=True, vad_filter=True)
    out: list[Segment] = []
    for i, s in enumerate(segs):
        words = [Word(w.start, w.end, w.word.strip()) for w in (s.words or [])]
        out.append(Segment(i, s.start, s.end, s.text.strip(), words))
    cache.write_text(json.dumps([asdict(s) for s in out], indent=1))
    return out
