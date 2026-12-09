"""One run of the cutter: one or more raw videos in, shorts + long-form + a manifest out.

Used by both the command line (`python -m autocut`) and the local app (`python -m autocut.server`).

Each video is first transcribed. Videos with talking are cut around the speech (as before). Videos with little or no
talking (action, B-roll, travel, pets) are cut by what happens on screen instead: motion, scene changes and loudness
(see visual.py), and get no captions.

With several videos the run also makes:
- a highlight reel: one vertical short with a few seconds from each video, in upload order;
- one long-form compilation: every video trimmed (pauses / dead stretches out) and joined in upload order.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .highlights import Clip, make_plan
from .render import (add_music, join, reporting, keep_intervals, probe, render_longform, render_piece, render_short,
                     words_in, write_captions)
from .transcribe import Segment, load_wav, transcribe
from . import visual


@dataclass
class Options:
    shorts: int = 3
    min_seconds: float = 20
    max_seconds: float = 60
    whisper_model: str = "small"
    language: str | None = None
    captions: bool = True
    make_shorts: bool = True
    make_longform: bool = True
    combine: bool = True        # several videos: also make a highlight reel from all of them
    music: bool = False         # put the music track (Settings) under clips without talking


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "clip"


def _noop(step: int, label: str, frac: float | None = None) -> None:
    pass


def talking(segments: list[Segment], duration: float) -> bool:
    """Enough speech to cut around? GUESS: at least 8 words covering a fifth of the video. Below that, a few
    shouted words over action footage shouldn't decide the edit."""
    words = sum(len(s.words) for s in segments)
    spoken = sum(s.end - s.start for s in segments)
    return words >= 8 and spoken >= 0.2 * duration


@dataclass
class Source:
    video: Path
    name: str
    duration: float
    width: int
    height: int
    work: Path
    segments: list[Segment] = field(default_factory=list)
    speech: bool = False
    plan_source: str = ""
    shorts: list[Clip] = field(default_factory=list)
    keep: list[tuple[float, float]] = field(default_factory=list)
    activity: visual.Activity | None = None
    longform_title: str = ""


def _label(text: str, i: int, n: int) -> str:
    return f"{text} (video {i} of {n})" if n > 1 else text


def _silent_length(opts: Options) -> float:
    # GUESS: action clips work shorter than talking ones; aim for the short end of the creator's range.
    return max(opts.min_seconds, min(20.0, opts.max_seconds))


def analyse(src: Source, opts: Options, n: int) -> None:
    if talking(src.segments, src.duration):
        src.speech = True
        plan = make_plan(src.segments, max(n, 1), opts.min_seconds, opts.max_seconds)
        src.plan_source = plan.source
        src.shorts = plan.shorts
        src.keep = keep_intervals(src.segments, set(plan.drop_segment_ids), src.duration)
        src.longform_title = plan.longform_title if plan.longform_title != "Untitled" else ""
        return
    wav = src.work / "audio.wav"
    samples = load_wav(wav) if wav.exists() else None
    act = visual.analyse(src.video, samples, src.duration)
    src.activity = act
    src.plan_source = "visual"
    stem = Path(src.name).stem
    for k, (a, b, score) in enumerate(visual.best_windows(act, _silent_length(opts), max(n, 1), min_len=5), 1):
        src.shorts.append(Clip(a, b, f"{stem} highlight {k}" if n > 1 else f"{stem} highlight",
                               "", f"no talking: the liveliest {b - a:.0f} s (motion, scene changes, sound; "
                                   f"score {score:.2f})"))
    src.keep = visual.keep_active(act)


def pick_round_robin(sources: list[Source], n: int) -> list[tuple[Source, Clip]]:
    """Up to n shorts overall, taking each video's best pick in turn so every video gets a chance."""
    out: list[tuple[Source, Clip]] = []
    queues = [list(s.shorts) for s in sources]
    while len(out) < n and any(queues):
        for s, q in zip(sources, queues):
            if q and len(out) < n:
                out.append((s, q.pop(0)))
    return out


def reel_bites(sources: list[Source], max_total: float) -> list[tuple[Source, float, float]]:
    """A few seconds from each video for the highlight reel, in upload order."""
    per = min(6.0, max(2.5, max_total / max(len(sources), 1)))
    bites = []
    total = 0.0
    for s in sources:
        if s.speech:
            # The opening sentence of this video's best talking moment (whole sentences, 3-8 s).
            first = s.shorts[0].start if s.shorts else s.segments[0].start
            segs = [g for g in s.segments if g.end > first]
            if not segs:
                continue
            a, b = segs[0].start, segs[0].end
            for g in segs[1:]:
                if b - a >= 3 or g.end - a > 8:
                    break
                b = g.end
            a, b = max(a - 0.1, 0), min(b + 0.25, s.duration, a + 8)
        else:
            win = visual.best_windows(s.activity, per, 1)
            if not win:
                continue
            a, b, _ = win[0]
        if total + (b - a) > max_total and bites:
            continue
        bites.append((s, a, b))
        total += b - a
    return bites


def run_many(videos: list[tuple[Path, str]], out: Path, opts: Options,
             progress: Callable[..., None] = _noop, music: Path | None = None) -> dict:
    """videos: (file, original name) in the order they should appear. Returns a manifest dict:
    {plan_source, duration, drafts: [...]}. Also writes out/plan.json."""
    t0 = time.time()
    total = len(videos)
    multi = total > 1
    music = music if (opts.music and music and music.is_file()) else None

    sources: list[Source] = []
    for i, (video, name) in enumerate(videos, 1):
        work = out / ".work" / (f"v{i:02d}" if multi else "")
        work.mkdir(parents=True, exist_ok=True)
        try:
            w, h, duration = probe(video)
        except (subprocess.CalledProcessError, KeyError, IndexError, ValueError):
            raise RuntimeError(f"Couldn't read {name}. It may be damaged or only partly copied; "
                               "try exporting it again as MP4 or MOV.") from None
        label = _label("Transcribing", i, total)
        progress(1, label, (i - 1) / total)
        segs = transcribe(video, work, opts.whisper_model, opts.language,
                          on_progress=lambda f, i=i, label=label: progress(1, label, (i - 1 + f) / total))
        sources.append(Source(video, name, duration, w, h, work, segs))

    n = opts.shorts if opts.make_shorts else 0
    for i, src in enumerate(sources, 1):
        # One video is one Claude answer with nothing to measure: no fraction, so the app estimates from time.
        progress(2, _label("Finding the strongest moments", i, total), (i - 1) / total if multi else None)
        analyse(src, opts, n)
        if multi:
            progress(2, _label("Finding the strongest moments", i, total), i / total)
    (out / "plan.json").write_text(json.dumps([
        {"name": s.name, "speech": s.speech, "picker": s.plan_source, "keep": s.keep,
         "shorts": [asdict(c) for c in s.shorts]} for s in sources], indent=2))

    drafts = []
    picks = pick_round_robin(sources, n)
    reel = multi and n and opts.combine
    jobs = len(picks) + (1 if reel else 0) or 1   # the reel counts as one more short
    progress(3, "Cutting shorts and reframing to 9:16", 0.0)
    for i, (src, clip) in enumerate(picks, 1):
        fname = f"short_{i:02d}_{slug(clip.title)}.mp4"
        cut = lambda f, i=i: progress(3, f"Cutting short {i} of {len(picks)}", (i - 1 + f) / jobs)
        with reporting(cut, clip.end - clip.start + 0.4):
            render_short(src.video, clip, src.segments, out / fname, captions=opts.captions and src.speech)
        if music and not src.speech:
            _with_music(out / fname, music)
        drafts.append({
            "id": f"s{i}", "kind": "Short", "file": fname, "seconds": round(clip.end - clip.start, 1),
            "start": round(clip.start, 2), "end": round(clip.end, 2), "source": src.name,
            "source_index": sources.index(src),
            "title": clip.title, "caption": clip.hook, "reason": clip.reason, "picker": src.plan_source,
        })

    if reel:
        progress(3, "Making a highlight reel from all videos", len(picks) / jobs)
        bites = reel_bites(sources, opts.max_seconds)
        if len(bites) >= 2:
            pieces = []
            for k, (src, a, b) in enumerate(bites):
                piece = out / ".work" / f"reel_{k:02d}.mp4"
                ass = None
                if opts.captions and src.speech:
                    ass = piece.with_suffix(".ass")
                    write_captions(words_in(src.segments, a, b), a, ass)
                progress(3, "Making a highlight reel from all videos", (len(picks) + k / len(bites)) / jobs)
                render_piece(src.video, a, b, piece, (1080, 1920), ass)
                pieces.append(piece)
            join(pieces, out / "reel.mp4", out / ".work")
            if music and not any(s.speech for s, _, _ in bites):
                _with_music(out / "reel.mp4", music)
            secs = sum(b - a for _, a, b in bites)
            drafts.append({
                "id": "reel", "kind": "Short", "file": "reel.mp4", "seconds": round(secs, 1),
                "source": ", ".join(s.name for s, _, _ in bites), "picker": "mix",
                "title": f"Highlights from {len(bites)} clips",
                "caption": "", "reason": f"{len(bites)} moments, one from each video, in upload order",
            })

    if opts.make_longform:
        progress(4, "Editing the long-form video", 0.0)
        if not multi:
            src = sources[0]
            with reporting(lambda f: progress(4, "Editing the long-form video", f), sum(b - a for a, b in src.keep)):
                render_longform(src.video, src.keep, out / "longform.mp4", src.work)
        else:
            # GUESS: the compilation takes the shape most of the videos have; the others get black bars.
            # Weighted by length, so a long landscape video isn't squeezed into an upright edit by two short clips.
            upright = sum(s.duration for s in sources if s.height > s.width) > sum(s.duration for s in sources) / 2
            size = (1080, 1920) if upright else (1920, 1080)
            parts = []
            for i, src in enumerate(sources, 1):
                label = _label("Editing the long-form video", i, total)
                part = out / ".work" / f"long_{i:02d}.mp4"
                # the joining at the end counts as one more video
                step = lambda f, i=i, label=label: progress(4, label, (i - 1 + f) / (total + 1))
                with reporting(step, sum(b - a for a, b in src.keep)):
                    render_longform(src.video, src.keep, part, src.work, size)
                parts.append(part)
            progress(4, "Joining the videos into one", total / (total + 1))
            with reporting(lambda f: progress(4, "Joining the videos into one", (total + f) / (total + 1)),
                           sum(b - a for s in sources for a, b in s.keep)):
                join(parts, out / "longform.mp4", out / ".work")
        if music and not any(s.speech for s in sources):
            _with_music(out / "longform.mp4", music)
        raw = sum(s.duration for s in sources)
        kept = sum(b - a for s in sources for a, b in s.keep)
        what = []
        if any(s.speech for s in sources):
            what.append("pauses" + (", retakes and false starts" if any(s.plan_source == "claude" for s in sources) else ""))
        if any(not s.speech for s in sources):
            what.append("dark or uneventful stretches")
        first = sources[0]
        title = (first.longform_title if not multi and first.longform_title else
                 Path(first.name).stem if not multi else f"{Path(first.name).stem} and {total - 1} more")
        drafts.append({
            "id": "long", "kind": "Long-form", "file": "longform.mp4", "seconds": round(kept, 1),
            "source": ", ".join(s.name for s in sources), "picker": "mix" if multi else first.plan_source,
            "title": title,
            "caption": (f"{total} videos joined. " if multi else "")
                       + f"Cut from {_mins(raw)} of raw footage to {_mins(kept)} "
                       f"({100 * (1 - kept / raw):.0f}% removed: {' and '.join(what)}).",
            "reason": "",
        })

    pickers = {s.plan_source for s in sources}
    plan_source = pickers.pop() if len(pickers) == 1 else "mix"
    return {"plan_source": plan_source, "duration": round(sum(s.duration for s in sources), 1),
            "videos": [{"name": s.name, "seconds": round(s.duration, 1), "speech": s.speech,
                        "picker": s.plan_source} for s in sources],
            "elapsed": round(time.time() - t0), "drafts": drafts}


def _mins(sec: float) -> str:
    return f"{sec:.0f} s" if sec < 90 else f"{sec / 60:.1f} min"


def _with_music(video: Path, music: Path) -> None:
    tmp = video.with_name(video.stem + "_music.mp4")
    add_music(video, music, tmp)
    tmp.replace(video)


def run(video: Path, out: Path, opts: Options, progress: Callable[..., None] = _noop,
        name: str | None = None, music: Path | None = None) -> dict:
    """A single video (kept for the command line and older callers)."""
    return run_many([(video, name or video.name)], out, opts, progress, music)
