"""Background music: a built-in library of free tracks sorted by mood, and mixing a track under a finished video.

Library: public-domain tracks (CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/) from OpenGameArt.org.
CC0 means anyone may use them for anything, including monetised videos, with no credit needed. Each track's
author and page are recorded in CATALOG and written to library/music-library/LICENSES.txt. The tracks are
downloaded once from opengameart.org into library/music-library. (Like any freely available music, a track could
still be wrongly claimed by someone else on YouTube; such a claim can be disputed with the CC0 page.)

Mixing: every clip keeps its own sound at full level and gets the music underneath, at the volume picked in Settings
or Review. Under talking the music dips further whenever the voice is there (sidechain ducking), so it fills the
pauses and never covers the words; clips without talking get a softer dip on their loud moments. The video picture is copied, never re-encoded, so mixing takes seconds.

Before the first mix, the clip without music is kept in .work/no-music/, so the track can be changed or removed later
from Review without cutting again.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path

from .render import AUDIO_OUT, _ff, probe

LICENSE = "CC0 1.0 (public domain)"
LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
SITE = "https://opengameart.org"

# The mood Claude picks for each draft (describe.py) chooses the shelf the track comes from.
MOODS = {
    "upbeat": "Upbeat",
    "chill": "Chill",
    "energetic": "Energetic",
    "funny": "Playful",
    "calm": "Calm",
    "dramatic": "Dramatic",
}


@dataclass(frozen=True)
class Track:
    id: str          # also the OpenGameArt page: /content/<id>
    title: str
    author: str
    file: str        # path of the audio file on opengameart.org
    mood: str
    feel: str = ""   # a few words on how it sounds, for Claude's pick (describe.py)

    @property
    def url(self) -> str:
        return SITE + "/sites/default/files/" + self.file

    @property
    def page(self) -> str:
        return SITE + "/content/" + self.id

    @property
    def local(self) -> str:
        return self.id + Path(self.file).suffix.lower()


# Every track below was checked on its page to carry the CC0 licence only (December 2026).
CATALOG: list[Track] = [
    Track("happy", "Happy", "Pro Sensory", "happy_song_1_0.mp3", "upbeat",
          "cheerful bright pop, medium tempo"),
    Track("sunny-side-up-updated-version", "Sunny Side Up", "Pro Sensory", "sunny_side_up_updated_version_0.mp3", "upbeat",
          "light cheerful feel-good pop"),
    Track("reggae", "Reggae", "Pro Sensory", "regea_0.mp3", "upbeat",
          "laid-back reggae groove, sunny"),
    Track("raspberry-jam", "Raspberry Jam", "congusbongus", "raspberry_jam.ogg", "upbeat",
          "funky upbeat new-jack-swing groove"),
    Track("catchy", "Catchy", "Spring Spring", "catchy_0.ogg", "upbeat",
          "catchy upbeat electronic pop"),
    Track("fruity", "Fruity", "Pro Sensory", "Fruity.wav", "upbeat",
          "short bouncy cheerful pop loop"),
    Track("hypnotic-chill-extended-4-minute-mix", "Hypnotic Chill", "cynicmusic", "2010_June_HypnoticChill_17.mp3", "chill",
          "steady chill drum-and-bass, background-friendly"),
    Track("funky-hip-hop-lofi-jam", "Funky Hip Hop Lofi Jam", "omfgdude", "CVP701Jam_0.ogg", "chill",
          "relaxed lo-fi hip-hop groove"),
    Track("basically-not-fusion-jazz", "(Basically not) Fusion Jazz", "Spring Spring", "fusion%20jazz_0.ogg", "chill",
          "light easy jazz"),
    Track("slow-stride", "Slow Stride", "isaiah658", "Slow%20Stride%20Loop_0.ogg", "chill",
          "slow smooth chill groove"),
    Track("calm-relax-1-synthwave-421k", "Synthwave 421k", "cynicmusic", "007_Synthwave_421k.mp3", "chill",
          "relaxed dreamy synthwave"),
    Track("sims-type-beat", "Sims Type-Beat", "bertsz", "ld45.flac", "chill",
          "easy-going casual beat, 80 bpm"),
    Track("liquid-flame", "Liquid Flame", "Of Far Different Nature",
          "Of%20Far%20Different%20Nature%20-%20Liquid%20Flame%20%28CC0%29.mp3", "energetic",
          "driving energetic electronic"),
    Track("drum-and-bass", "Drum and Bass", "bertsz", "ld47.wav", "energetic",
          "fast drum-and-bass loop"),
    Track("tech-rave", "Tech Rave", "Frenchyboy", "TechRaveFaster.wav", "energetic",
          "fast pounding dance/rave"),
    Track("montage", "Montage", "wipics", "montage_0.mp3", "energetic",
          "energetic sports-montage music"),
    Track("free-fall", "Free Fall", "TAD", "Free%20Fall_0.mp3", "energetic",
          "fast 8-bit chiptune (game-like)"),
    Track("hyperflight-racing", "Hyperflight Racing", "cynicmusic",
          "2012_november_fakeAwake04%20back%20to%20A%20minor.wav", "energetic",
          "racing electronic with acid bass"),
    Track("talking-cute", "Talking Cute", "Pro Sensory", "Talking%20Cute.wav", "funny",
          "cute light playful"),
    Track("cute-bass", "Cute Bass", "Pro Sensory", "cute_bass_0.mp3", "funny",
          "cute bouncy bass line"),
    Track("greens-are-good-for-you", "Greens Are Good for You", "Pro Sensory", "Greens%20are%20good%20for%20you.wav", "funny",
          "quirky playful"),
    Track("wild-jazz", "Wild Jazz", "Pro Sensory", "wild_jazz_0.mp3", "funny",
          "wild fast comedic jazz"),
    Track("bouncy-hamster-dancing-menu-music", "Bouncy Hamster Dancing", "cynicmusic", "AlexBouncyMaster.wav", "funny",
          "silly bouncy cartoon-like"),
    Track("im-misbehaving", "I'm Misbehaving", "Pro Sensory", "I%27m%20Misbehaving_0.wav", "funny",
          "mischievous sneaky playful"),
    Track("just-you-and-me-guitar", "Just You and Me", "Pro Sensory", "Just%20you%20and%20me_2.mp3", "calm",
          "soft warm acoustic guitar"),
    Track("serenade-guitar", "Serenade", "Pro Sensory", "Serenade.wav", "calm",
          "gentle romantic guitar"),
    Track("calm-piano-1-vaporware", "Vaporware", "cynicmusic", "003_Vaporware_2.mp3", "calm",
          "calm soft piano"),
    Track("calm-ambient-1-synthwave-4k", "Synthwave 4k", "cynicmusic", "001_Synthwave_4k_0.mp3", "calm",
          "calm ambient pads"),
    Track("november-snow", "November Snow", "cynicmusic", "155%20November_snow-33_tape_leveled.mp3", "calm",
          "ethereal ambient downtempo, lo-fi"),
    Track("the-love-cycle-guitar", "The Love Cycle", "Pro Sensory", "The%20love%20Cycle%20%28Guitar%29_0.mp3", "calm",
          "tender acoustic guitar"),
    Track("contemplation-0", "Contemplation", "Joth", "Contemplation.mp3", "calm",
          "quiet ambient texture, no melody"),
    Track("the-hope", "The Hope", "TAD", "Hope.mp3", "dramatic",
          "hopeful uplifting orchestral"),
    Track("new-sunrise", "New Sunrise", "nene", "New%20Sunrise.wav", "dramatic",
          "cinematic film score, builds slowly"),
    Track("epic-endgame-cinematic", "Epic Endgame", "cynicmusic", "ChoirChordsBassMaster.wav", "dramatic",
          "dramatic choir, horns and deep bass"),
    Track("a-legend-will-rise-orchestral", "A Legend Will Rise", "CodeManu", "A%20Legend%20Will%20Rise.mp3", "dramatic",
          "heroic orchestral"),
    Track("determined-pursuit-epic-orchestra-loop", "Determined Pursuit", "Emma_MA", "determined_pursuit_loop.wav", "dramatic",
          "frantic epic orchestra, chase/action"),
    Track("heavy-heist", "Heavy Heist", "bertsz", "LD40%20Heavy%20Heist.flac", "dramatic",
          "tense sneaky chiptune heist"),
]
BY_ID = {t.id: t for t in CATALOG}

# Music volume, 0-100 (Settings and Review). The video's own sound always stays at full level (about -14 LUFS after
# cutting); the music bed is levelled to bed_lufs(volume) before ducking, so 20 sits well in the background.
VOLUMES = [10, 20, 35, 50, 70]
DEFAULT_VOLUME = 20
_OLD_LEVELS = {"low": 10, "medium": 20, "high": 35}


def volume_of(v) -> int:
    """0-100 from a number or an older low/medium/high setting."""
    if isinstance(v, str) and v in _OLD_LEVELS:
        return _OLD_LEVELS[v]
    try:
        return max(1, min(100, int(float(v))))
    except (TypeError, ValueError):
        return DEFAULT_VOLUME


def bed_lufs(volume: int) -> float:
    return round(max(-50 + 0.6 * volume_of(volume), -50) if volume_of(volume) <= 20 else min(-38 + 0.8 * (volume_of(volume) - 20), -10), 1)
    # 10 -> -44, 20 -> -38 (default), 35 -> -26, 50 -> -14, 70 -> -10: clearly louder steps above the default

_dl_lock = threading.Lock()
_state = {"busy": False, "error": "", "done": 0}


# ---------- the library on disk ----------

def ready(lib: Path, t: Track) -> bool:
    f = lib / t.local
    return f.is_file() and f.stat().st_size > 100_000


def _fetch(t: Track, dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(t.url, headers={"User-Agent": "Mozilla/5.0 (CreatorApp music library)"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 16)
    if tmp.stat().st_size < 100_000 or _seconds(tmp) < 10:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{t.title}: the download is not a playable audio file")
    os.replace(tmp, dest)


def ensure(lib: Path, moods: set[str] | None = None) -> list[str]:
    """Download missing tracks (only these moods, if given). Returns error messages; never raises."""
    errors: list[str] = []
    with _dl_lock:
        lib.mkdir(parents=True, exist_ok=True)
        _state["busy"] = True
        try:
            for t in CATALOG:
                if (moods and t.mood not in moods) or ready(lib, t):
                    continue
                try:
                    _fetch(t, lib / t.local)
                except Exception as e:      # offline, site changed, ...: the other tracks still work
                    errors.append(f"{t.title}: {e}")
            _write_licenses(lib)
        finally:
            _state.update(busy=False, done=sum(ready(lib, t) for t in CATALOG),
                          error=errors[0][:200] if errors else "")
    return errors


def ensure_async(lib: Path) -> None:
    if not _state["busy"]:
        threading.Thread(target=ensure, args=(lib,), daemon=True, name="music-download").start()


def _write_licenses(lib: Path) -> None:
    lines = ["Built-in music library of Creator App", "",
             f"All tracks: {LICENSE}, {LICENSE_URL}",
             "Free for any use, including monetised videos, with no credit needed.", ""]
    for t in CATALOG:
        if ready(lib, t):
            lines.append(f'"{t.title}" by {t.author}  |  mood: {t.mood}  |  page: {t.page}  |  file: {t.url}')
    (lib / "LICENSES.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def status(lib: Path) -> dict:
    return {"tracks": [{"id": t.id, "title": t.title, "author": t.author, "page": t.page, "mood": t.mood, "mood_name": MOODS[t.mood],
                        "ready": ready(lib, t)} for t in CATALOG],
            "moods": MOODS, "busy": _state["busy"], "error": _state["error"],
            "ready": sum(ready(lib, t) for t in CATALOG), "total": len(CATALOG),
            "license": LICENSE, "license_url": LICENSE_URL}


def guess_mood(draft: dict) -> str:
    """Without Claude: talking clips get something chill, action without talking something upbeat."""
    if draft.get("speech", True):
        return "calm" if draft.get("kind") == "Long-form" else "chill"
    return "energetic" if draft.get("id") == "reel" else "upbeat"


def pick(lib: Path, mood: str | None, key: str, avoid: set[str] = frozenset()) -> Track | None:
    """A downloaded track for this mood, the same one for the same key, preferring ones not used yet in this job."""
    shelf = [t for t in CATALOG if t.mood == mood and ready(lib, t)] or [t for t in CATALOG if ready(lib, t)]
    if not shelf:
        return None
    start = zlib.crc32(key.encode()) % len(shelf)
    order = shelf[start:] + shelf[:start]
    return next((t for t in order if t.id not in avoid), order[0])


# ---------- mixing ----------

def _seconds(f: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                         capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def _has_audio(f: Path) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                          "-of", "csv=p=0", str(f)], capture_output=True, text=True)
    return bool(out.stdout.strip())


def mix(video: Path, tracks: list[Path], out: Path, speech: bool, volume=DEFAULT_VOLUME) -> None:
    """Put music under `video` (written to `out`), keeping the video's own sound at full level. Several tracks play
    one after another with a 2 s crossfade, so a long-form doesn't loop one song ten times; if they still run out,
    the last one loops."""
    _, _, dur = probe(video)
    bed = bed_lufs(volume)
    lens = [max(_seconds(t), 1.0) for t in tracks]
    seq: list[int] = []
    total = 0.0
    while total < dur + 1 and len(seq) < 12:
        k = len(seq) % len(tracks)
        total += lens[k] - (2 if seq else 0)
        seq.append(k)
    loop = total < dur + 1          # still too short (one short track, or a very long video): the last one loops
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video.resolve())]
    for n, k in enumerate(seq):
        cmd += (["-stream_loop", "-1"] if loop and n == len(seq) - 1 else []) + ["-i", str(tracks[k].resolve())]
    fmt = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
    parts = [f"[{n + 1}:a]{fmt}[m{n}]" for n in range(len(seq))]
    last = "m0"
    for n in range(1, len(seq)):
        parts.append(f"[{last}][m{n}]acrossfade=d=2[x{n}]")
        last = f"x{n}"
    fade = min(2.0, dur / 4)
    tail = (f"atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,loudnorm=I={bed}:TP=-2,{fmt},"
            f"afade=t=in:d=0.4,afade=t=out:st={max(dur - fade, 0):.3f}:d={fade:.3f}")
    if _has_audio(video):
        parts.append(f"[{last}]{tail}[mus]")
        parts.append(f"[0:a]{fmt},asplit=2[orig][key]")
        # Talking: push the music down ~15 dB while the voice is there, back up gently in the pauses.
        # No talking: a softer dip, so loud moments of the clip's own sound (a hit, a crowd, an engine) come through.
        duck = ("threshold=0.015:ratio=12:attack=15:release=600:knee=4" if speech
                else "threshold=0.03:ratio=4:attack=20:release=500:knee=6")
        parts.append(f"[mus][key]sidechaincompress={duck}[duck]")
        parts.append("[orig][duck]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]")
    else:
        parts.append(f"[{last}]{tail}[a]")
    graph = ";".join(parts)
    _ff(cmd + ["-filter_complex", graph, "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-t", f"{dur:.3f}"]
        + AUDIO_OUT + ["-movflags", "+faststart", str(out.resolve())],
        check=True, capture_output=True, text=True)


def _place(src: Path, dest: Path) -> None:
    try:
        if dest.exists():
            dest.unlink()
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def set_track(video: Path, tracks: list[Path], speech: bool, volume=DEFAULT_VOLUME) -> None:
    """Give `video` this music (empty list = its own sound back). Keeps the version without music the first time."""
    keep = video.parent / ".work" / "no-music"
    keep.mkdir(parents=True, exist_ok=True)
    dry = keep / video.name
    if not dry.exists():
        os.replace(video, dry)
    tmp = video.with_name(video.stem + "_music.mp4")
    if tracks:
        mix(dry, tracks, tmp, speech, volume)
    else:
        _place(dry, tmp)
    os.replace(tmp, video)


def playlist(lib: Path, first: Track) -> list[Path]:
    """The chosen track first, then the rest of its mood (for videos longer than one track)."""
    rest = [t for t in CATALOG if t.mood == first.mood and t.id != first.id and ready(lib, t)]
    return [lib / first.local] + [lib / t.local for t in rest]
