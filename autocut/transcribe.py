"""Speech-to-text with word-level timestamps (faster-whisper, runs locally on CPU)."""
from __future__ import annotations

import json
import os
import time
import re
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


# ---------- speed: use an NVIDIA graphics card when there is one ----------
_MODELS: dict = {}
_GPU: dict = {}

_FILLER_PROMPT = {
    "de": "Ähm, also, äh, ich hab, ähm, das hier gemacht. Hm, ja.",
    "en": "Um, so, uh, I did, um, this thing here. Hmm, yeah.",
    "": "Um, uh, ähm, äh, hmm.",
}


def _cuda_ready() -> bool:
    """True if faster-whisper can run on an NVIDIA card. On Windows the CUDA libraries come from pip packages
    (nvidia-cublas-cu12, nvidia-cudnn-cu12), installed by start.bat when it finds an NVIDIA card."""
    if "cuda" in _GPU:
        return _GPU["cuda"]
    ok = False
    try:
        import ctranslate2
        ok = ctranslate2.get_cuda_device_count() > 0
        if ok and os.name == "nt":
            import importlib.util
            for pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime"):
                try:
                    spec = importlib.util.find_spec(pkg)
                except ModuleNotFoundError:
                    spec = None
                for loc in (spec.submodule_search_locations if spec else None) or []:
                    b = Path(loc) / "bin"
                    if b.is_dir():
                        os.add_dll_directory(str(b))
                        os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        ok = False
    _GPU["cuda"] = ok
    return ok


# Windows can't make the symlinks huggingface_hub likes; it copies instead, which is fine. Don't warn about it.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# The newer "xet" transfer has been seen to hang for good on a home connection (behind a VPN); the plain download
# is fine for files this size.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
STALL_SECONDS = 90
_DOWNLOADS: dict = {}

MODEL_MB = {"tiny": 75, "base": 145, "small": 484, "medium": 1530, "large-v2": 3090, "large-v3": 3090,
            "large": 3090, "distil-large-v3": 1510, "turbo": 1620, "large-v3-turbo": 1620}


def _real_size(f: Path) -> int:
    """Bytes in f right now. On Windows a file that another program is still writing keeps its old size (often 0) in
    the folder listing that stat() reads until it is closed; asking an open handle gives the real size."""
    try:
        with open(f, "rb") as fh:
            return os.fstat(fh.fileno()).st_size
    except OSError:
        try:
            return f.stat().st_size
        except OSError:
            return 0


def _lock_held(lock: Path) -> bool:
    """True if another program holds this huggingface_hub download lock (i.e. is downloading that file now)."""
    try:
        from filelock import FileLock, Timeout
    except ImportError:
        return False
    try:
        fl = FileLock(str(lock), timeout=0)
        fl.acquire()
    except Timeout:
        return True
    except OSError:
        return False
    fl.release()
    return False


def model_path(size: str, on_download=None) -> str:
    """The speech model on disk. The first time a size is used it is downloaded (75 MB to 3 GB); on_download(0..1)
    follows the download by watching the files grow, since huggingface_hub reports nothing we can hook into."""
    from faster_whisper.utils import download_model

    try:
        return download_model(size, local_files_only=True)
    except Exception:
        pass
    import threading

    from huggingface_hub import constants
    from faster_whisper.utils import _MODELS as REPOS

    repo = REPOS.get(size, size)
    folder = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    expect = MODEL_MB.get(size, 500) * 1024 * 1024

    def on_disk() -> int:
        try:
            return sum(_real_size(f) for f in folder.rglob("*") if f.is_file())
        except OSError:
            return 0

    def fallback(reason: str):
        for other in ("small", "base", "medium", "tiny", "large-v3"):
            if other == size:
                continue
            try:
                path = download_model(other, local_files_only=True)
            except Exception:
                continue
            print(f"The {size} speech model isn't downloaded yet ({reason}); using {other} for now.")
            return path
        return None

    def busy_elsewhere() -> bool:
        # Another program (an earlier server, or a download window) is already fetching this model. A second
        # download would only queue behind its lock, so don't wait for it. Best sign: huggingface_hub's lock for the
        # file is held. Otherwise: an unfinished file grows over a couple of seconds (real sizes; on Windows the
        # listing's size and time don't move while another program writes it, so they can't be used).
        try:
            locks = Path(constants.HF_HUB_CACHE) / ".locks" / folder.name
            if locks.is_dir() and any(_lock_held(f) for f in locks.glob("*.lock")):
                return True
            parts = list(folder.rglob("*.incomplete"))
            if not parts:
                return False
            before = [_real_size(f) for f in parts]
            time.sleep(2)
            return any(_real_size(f) > b for f, b in zip(parts, before))
        except OSError:
            return False

    job = _DOWNLOADS.get(size)
    if job is not None and job.get("slow") and job["thread"].is_alive():
        # This job already found the download too slow to wait for; later jobs go straight to the smaller model.
        path = fallback("still downloading in the background")
        if path:
            return path
    if (job is None or not job["thread"].is_alive()) and busy_elsewhere():
        path = fallback("downloading in another window")
        if path:
            return path
    if job is None or not job["thread"].is_alive():
        # Runs in its own thread and keeps going in the background if this job gives up waiting for it, so the
        # next job finds the model ready. Left-over pieces of earlier broken downloads don't count as progress.
        job = {"result": {}, "base": on_disk()}

        def fetch(result=job["result"]):
            try:
                result["path"] = download_model(size)
            except Exception as e:
                result["error"] = e

        job["thread"] = threading.Thread(target=fetch, daemon=True)
        job["thread"].start()
        _DOWNLOADS[size] = job
    result, base = job["result"], job["base"]
    t = job["thread"]
    began = time.time()
    last, last_change = -1, began
    report = on_download or (lambda f: None)
    report(0.0)
    while t.is_alive():
        t.join(1.0)
        got = max(on_disk() - base, 0)
        if got != last:
            last, last_change = got, time.time()
        try:
            report(min(got / expect, 0.99))
        except Exception:
            pass
        waited = time.time() - began
        if time.time() - last_change > STALL_SECONDS:
            job["slow"] = True
            break   # stuck
        if waited > 30 and got / waited * 600 < expect - got:
            job["slow"] = True
            break   # more than about 10 more minutes at this speed: don't hold the job up for it
    if "path" in result:
        report(1.0)
        return result["path"]
    # Stuck or failed: use a smaller model that is already on this computer rather than wait forever.
    for other in ("small", "base", "medium", "tiny", "large-v3"):
        if other == size:
            continue
        try:
            path = download_model(other, local_files_only=True)
        except Exception:
            continue
        print(f"The {size} speech model isn't downloaded yet ({result.get('error') or 'slow or stalled download'}); "
              f"using {other}, which is already on this computer. The download carries on in the background.")
        return path
    raise RuntimeError(f"Couldn't download the speech model ({size}). Check the internet connection (a VPN can "
                       "block it) and try again.")


def _model(size: str, on_download=None):
    from faster_whisper import WhisperModel

    # Keyed by the files actually loaded: a job that fell back to a smaller model doesn't pin later jobs to it.
    path = model_path(size, on_download)
    if path in _MODELS:
        return _MODELS[path]
    model = None
    if _GPU.get("ok", True) and _cuda_ready():
        try:
            model = WhisperModel(path, device="cuda", compute_type="float16")
            model._on_gpu = True
        except Exception as e:
            print(f"Couldn't use the graphics card for transcription ({e}); using the processor.")
            model = None
    if model is None:
        model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=max(os.cpu_count() or 4, 4))
        model._on_gpu = False
    _MODELS[path] = model
    return model


def _on_gpu(model) -> bool:
    return getattr(model, "_on_gpu", False)


def _peek(segs):
    """Work out the first segment now, so a missing CUDA library shows up inside the try below (and falls back to
    the processor) instead of halfway through the progress loop. The rest still streams, with progress."""
    import itertools
    it = iter(segs)
    try:
        first = next(it)
    except StopIteration:
        return iter(())
    return itertools.chain([first], it)


def device_label() -> str:
    m = next(iter(_MODELS.values()), None)
    return "graphics card" if m is not None and _on_gpu(m) else "processor"


def transcribe(video: Path, workdir: Path, model_size: str = "small", language: str | None = None,
               on_progress=None, on_download=None) -> list[Segment]:
    """on_progress(fraction) is called as the speech is worked through (0..1); on_download(fraction) while the
    speech model is downloaded, the first time a model size is used."""
    cache = workdir / "transcript.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
        return [Segment(**{**s, "words": [Word(**w) for w in s["words"]]}) for s in raw]

    wav = workdir / "audio.wav"
    if not has_audio(video):  # e.g. a screen recording or a clip exported without sound
        cache.write_text("[]")
        return []
    extract_audio(video, wav)

    model = _model(model_size, on_download)
    # Pass the samples, not the path: faster-whisper's own decoder (PyAV) breaks with av>=19.
    # The prompt nudges Whisper to write down "ähm"/"um" instead of silently dropping them, so the editor can cut them.
    prompt = _FILLER_PROMPT.get((language or "").lower()[:2], _FILLER_PROMPT[""])
    try:
        segs, info = model.transcribe(load_wav(wav), language=language, word_timestamps=True, vad_filter=True,
                                      initial_prompt=prompt)
        segs = _peek(segs) if _on_gpu(model) else segs
    except Exception as e:
        if not _on_gpu(model):
            raise
        print(f"Graphics card transcription failed ({e}); using the processor instead.")
        _MODELS.clear()
        _GPU["ok"] = False
        model = _model(model_size, on_download)
        segs, info = model.transcribe(load_wav(wav), language=language, word_timestamps=True, vad_filter=True,
                                      initial_prompt=prompt)
    if _on_gpu(model):
        _GPU["ok"] = True
    out: list[Segment] = []
    total = getattr(info, "duration", 0) or 0
    for i, s in enumerate(segs):
        if on_progress and total:
            on_progress(min(s.end / total, 1.0))
        words = [Word(w.start, w.end, w.word.strip()) for w in (s.words or [])]
        out.append(Segment(i, s.start, s.end, s.text.strip(), words))
    cache.write_text(json.dumps([asdict(s) for s in out], indent=1))
    return out


# ---------- sentences and filler words ----------

FILLERS = {"äh", "ähm", "öhm", "öh", "ehm", "hm", "hmm", "mhm", "um", "uh", "uhm", "umm", "er", "erm", "ah", "eh"}


def bare(text: str) -> str:
    return re.sub(r"[^\w']+", "", text.lower())


def is_filler(w: Word) -> bool:
    return bare(w.text) in FILLERS


@dataclass
class Sentence:
    id: int
    start: float
    end: float
    words: list[Word]
    pause_before: float

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def sentences(segments: list[Segment], max_words: int = 30, gap: float = 0.8) -> list[Sentence]:
    """Words regrouped into sentences: split after . ? ! (and … ), at long pauses, or when one runs on too long.
    Whisper segments often break mid-sentence, so editing on sentences gives cleaner in and out points."""
    words = [w for s in segments for w in (s.words or [Word(s.start, s.end, s.text)]) if w.text.strip()]
    out: list[Sentence] = []
    cur: list[Word] = []
    prev_end = 0.0

    def flush():
        if cur:
            pause = cur[0].start - prev_end if out or prev_end else cur[0].start
            out.append(Sentence(len(out), cur[0].start, cur[-1].end, list(cur), max(pause, 0.0)))

    for i, w in enumerate(words):
        if cur and (w.start - cur[-1].end > gap or len(cur) >= max_words):
            flush()
            prev_end = cur[-1].end
            cur = []
        cur.append(w)
        if re.search(r"[.?!…]$", w.text) and not re.fullmatch(r"\d+\.", w.text):
            flush()
            prev_end = w.end
            cur = []
    flush()
    return out
