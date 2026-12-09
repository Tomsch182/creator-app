"""One run of the cutter: raw videos (and photos) in, shorts + long-form + a manifest out.

Used by both the command line (`python -m autocut`) and the local app (`python -m autocut.server`).

Each video is transcribed, then cut like an editor would:
- Talking videos are read as whole sentences. Shorts open on a hook and end on a finished thought; pauses, "ähm"s and
  dropped sentences inside them become jump cuts, with alternating punch-in framing. Long-form drops retakes and false
  starts and tightens pauses. (highlights.py picks; render.py cuts.)
- Videos with little or no talking (action, B-roll, travel, pets) are cut by what happens on screen: motion, scene
  changes and loudness (see visual.py), and get no captions.
- Photos sent with the videos become cutaways (a slow Ken Burns move) where Claude finds the sentence they illustrate,
  or their own few seconds in the highlight reel and the long-form edit.

With several items the run also makes:
- a highlight reel: one vertical short with a few seconds from each video and photo, in upload order;
- one long-form compilation: every video trimmed and joined in upload order.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .highlights import Clip, Plan, make_plan
from .render import (CaptionStyle, Cutaway, Track, add_music, edit_words, face_track, gpu_encoder, is_photo, join,
                     longform_size, merge_spans, normalise_photo, probe, punch_ins, render_edit, render_photo,
                     reporting, write_captions)
from .transcribe import Segment, Sentence, load_wav, transcribe
from .highlights import tighten, _all_words, _word_index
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
    cap_style: str = "bold"     # bold | karaoke | clean | minimal
    cap_pos: str = "lower"      # lower | middle | top
    cap_words: int = 3          # words on screen at once
    cap_color: str = "#FACC15"  # colour of the word being said
    framing: str = "face"       # wide video into 9:16: face | center | fit
    hook_title: bool = False    # big hook text on the first seconds of each short
    zoom_cuts: bool = True      # alternate punch-in framing at jump cuts


def options_from(d: dict) -> Options:
    """Options from the app's settings. Unknown keys (an older or newer app) are ignored; wrong types are refused."""
    import dataclasses
    names = {f.name for f in dataclasses.fields(Options)}
    if not isinstance(d, dict):
        raise TypeError("options must be an object")
    return Options(**{k: v for k, v in d.items() if k in names})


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
    plan: Plan | None = None
    order: int = 0           # position in the upload (photos included)
    _track: Track | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def track(self) -> Track:
        """Face path over the whole video, worked out once (shorts and long-form share it)."""
        with self._lock:
            if self._track is None:
                self._track = face_track(self.video, 0, self.duration, per_second=3)
            return self._track


@dataclass
class Photo:
    path: Path      # normalised JPEG
    name: str
    order: int
    used_long: bool = False


def _label(text: str, i: int, n: int) -> str:
    return f"{text} (video {i} of {n})" if n > 1 else text


def _silent_length(opts: Options) -> float:
    # GUESS: action clips work shorter than talking ones; aim for the short end of the creator's range.
    return max(opts.min_seconds, min(20.0, opts.max_seconds))


def longform_spans(sents: list[Sentence], drop: set[int], duration: float) -> list[tuple[float, float]]:
    """Everything that's kept, sentence runs at a time: dropped sentences go, pauses over half a second shrink,
    stand-alone fillers go. A bit more breathing room than in shorts."""
    words = _all_words(sents)
    idx = _word_index(words)
    spans: list[tuple[float, float]] = []
    run: list[Sentence] = []

    def flush():
        if run:
            spans.extend(tighten(words, idx[id(run[0].words[0])], idx[id(run[-1].words[-1])],
                                 max_pause=0.5, keep_pause=0.2, duration=duration))
            run.clear()

    for s in sents:
        if s.id in drop:
            flush()
        else:
            run.append(s)
    flush()
    return merge_spans(spans)


def analyse(src: Source, opts: Options, n: int, photos: list[Photo]) -> None:
    if talking(src.segments, src.duration):
        src.speech = True
        plan = make_plan(src.segments, max(n, 1), opts.min_seconds, opts.max_seconds, src.duration,
                         [p.path for p in photos][:12])
        src.plan = plan
        src.plan_source = plan.source
        src.shorts = plan.shorts
        src.keep = longform_spans(plan.sentences, set(plan.drop_sentences), src.duration)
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
                                   f"score {score:.2f})", score=score))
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


def reel_bites(sources: list[Source], max_total: float) -> list[tuple[Source, list[tuple[float, float]]]]:
    """A few seconds from each video for the highlight reel, in upload order: for talking videos the opening
    sentences of their best moment (whole sentences, 3-8 s), for the others their liveliest stretch."""
    per = min(6.0, max(2.5, max_total / max(len(sources), 1)))
    bites = []
    total = 0.0
    for s in sources:
        if s.speech:
            if s.shorts:
                spans = s.shorts[0].spans
                # Without a cold open, the short's first spans; with one, the teaser line itself.
                take, got = [], 0.0
                for a, b in spans:
                    if got >= 3 or got + (b - a) > 8:
                        break
                    take.append((a, b))
                    got += b - a
                if not take:
                    a, b = spans[0]
                    take = [(a, min(b, a + 8))]
            else:
                g = s.segments[0]
                take = [(max(g.start - 0.1, 0), min(g.end + 0.25, g.start + 8))]
        else:
            win = visual.best_windows(s.activity, per, 1)
            if not win:
                continue
            take = [(win[0][0], win[0][1])]
        secs = sum(b - a for a, b in take)
        if total + secs > max_total and bites:
            continue
        bites.append((s, take))
        total += secs
    return bites


def edit_time(t: float, spans: list[tuple[float, float]]) -> float | None:
    """Where source time t lands in an edit made of spans (None if it was cut out and nothing follows)."""
    off = 0.0
    for a, b in spans:
        if t < a:
            return off
        if t <= b:
            return off + t - a
        off += b - a
    return None


def _cutaways(cues: list[tuple[float, int]], spans: list[tuple[float, float]], photos: list[Photo],
              work: Path, size: tuple[int, int], cover: bool, seconds: float = 2.6) -> list[Cutaway]:
    total = sum(b - a for a, b in spans)
    out: list[Cutaway] = []
    for k, (t, p) in enumerate(cues):
        at = edit_time(t + 0.3, spans)
        if at is None or p >= len(photos):
            continue
        at = min(at, max(total - seconds - 0.2, 0))
        if out and at < out[-1].at + out[-1].seconds + 0.5:   # keep cutaways apart
            continue
        clip = work / f"photo_{p:02d}_{size[0]}x{size[1]}_{'c' if cover else 'f'}_{k}.mp4"
        render_photo(photos[p].path, seconds, clip, size, cover=cover, k=p + k)
        out.append(Cutaway(at, seconds, clip))
    return out


def _spread(photos: list[Photo], src: Source, spans: list[tuple[float, float]]) -> list[tuple[float, int]]:
    """Photos nobody placed: spread over the long-form edit at sentence starts, evenly."""
    left = [i for i, p in enumerate(photos) if not p.used_long]
    if not left or not src.plan or not src.plan.sentences:
        return []
    starts = [s.start for s in src.plan.sentences if edit_time(s.start, spans) is not None]
    if not starts:
        return []
    total = src.duration
    cues = []
    for k, i in enumerate(left):
        want = total * (k + 1) / (len(left) + 1)
        cues.append((min(starts, key=lambda t: abs(t - want)), i))
    return sorted(cues)


def chapters_text(chapters: list[tuple[float, str]], spans: list[tuple[float, float]], total: float) -> str:
    """YouTube chapters on the edited timeline: start at 0:00, at least 3, each at least 10 seconds."""
    marks = []
    for t, title in chapters:
        at = edit_time(t, spans)
        if at is None:
            continue
        if not marks:
            at = 0.0
        if marks and at - marks[-1][0] < 10:
            continue
        marks.append((at, title.strip()))
    if len(marks) < 3 or total - marks[-1][0] < 10:
        return ""
    return "\n".join(f"{int(at // 60)}:{int(at % 60):02d} {title}" for at, title in marks)


def workers() -> int:
    """How many shorts to cut at once. The graphics card encoder takes three easily; on the processor alone, x264
    already uses every core, so two at a time only helps on bigger CPUs."""
    if os.environ.get("CREATOR_APP_WORKERS"):
        return max(1, int(os.environ["CREATOR_APP_WORKERS"]))
    cpus = os.cpu_count() or 4
    return 3 if gpu_encoder() else (2 if cpus >= 8 else 1)


def run_many(videos: list[tuple[Path, str]], out: Path, opts: Options,
             progress: Callable[..., None] = _noop, music: Path | None = None) -> dict:
    """videos: (file, original name) in the order they should appear; photos may be among them. Returns a manifest:
    {plan_source, duration, drafts: [...]}. Also writes out/plan.json."""
    t0 = time.time()
    music = music if (opts.music and music and music.is_file()) else None
    (out / ".work").mkdir(parents=True, exist_ok=True)

    photos: list[Photo] = []
    clips: list[tuple[int, Path, str]] = []
    for order, (f, name) in enumerate(videos):
        if is_photo(f) or is_photo(Path(name)):
            norm = out / ".work" / f"photo_{len(photos):02d}.jpg"
            photos.append(Photo(normalise_photo(f, norm), name, order))
        else:
            clips.append((order, f, name))
    if not clips:
        raise RuntimeError("Add at least one video. Photos go into the videos made from it.")
    total = len(clips)

    sources: list[Source] = []
    for i, (order, video, name) in enumerate(clips, 1):
        work = out / ".work" / (f"v{i:02d}" if total > 1 else "")
        work.mkdir(parents=True, exist_ok=True)
        try:
            w, h, duration = probe(video)
        except (subprocess.CalledProcessError, KeyError, IndexError, ValueError):
            raise RuntimeError(f"Couldn't read {name}. It may be damaged or only partly copied; "
                               "try exporting it again as MP4 or MOV.") from None
        label = _label("Transcribing", i, total)
        progress(1, label, (i - 1) / total)
        segs = transcribe(video, work, opts.whisper_model, opts.language,
                          on_progress=lambda f, i=i, label=label: progress(1, label, (i - 1 + f) / total),
                          on_download=lambda f: progress(1, f"Downloading the speech model ({opts.whisper_model}, "
                                                            "one time only)", f))
        sources.append(Source(video, name, duration, w, h, work, segs, order=order))

    n = opts.shorts if opts.make_shorts else 0
    for i, src in enumerate(sources, 1):
        # One video is one Claude answer with nothing to measure: no fraction, so the app estimates from time.
        progress(2, _label("Finding the strongest moments", i, total), (i - 1) / total if total > 1 else None)
        analyse(src, opts, n, photos)
        if total > 1:
            progress(2, _label("Finding the strongest moments", i, total), i / total)
    (out / "plan.json").write_text(json.dumps([
        {"name": s.name, "speech": s.speech, "picker": s.plan_source, "keep": s.keep,
         "note": s.plan.note if s.plan else "",
         "drop_sentences": s.plan.drop_sentences if s.plan else [],
         "sentences": [{"id": x.id, "start": round(x.start, 2), "end": round(x.end, 2), "text": x.text}
                       for x in (s.plan.sentences if s.plan else [])],
         "shorts": [asdict(c) for c in s.shorts]} for s in sources], indent=2, ensure_ascii=False), encoding="utf-8")

    style = CaptionStyle(opts.cap_style, opts.cap_pos, int(opts.cap_words or 3), opts.cap_color)
    vert = (1080, 1920)
    drafts = []
    picks = pick_round_robin(sources, n)
    reel = (total + len(photos) > 1) and n and opts.combine and (total > 1 or photos)
    jobs = len(picks) + (1 if reel else 0) or 1   # the reel counts as one more short
    done = [0.0] * jobs
    plock = threading.Lock()

    def bump(k: int, f: float, what: str | None = None) -> None:
        # Shorts are cut in parallel, so one steady label for all of them rather than labels flipping between shorts.
        with plock:
            done[k] = f
            finished = sum(1 for i, x in enumerate(done[:len(picks)]) if x >= 1.0)
            label = what or (f"Cutting {len(picks)} shorts at once ({finished} done)" if len(picks) > 1 and workers() > 1
                             else f"Cutting short {min(finished + 1, len(picks))} of {len(picks)}")
            progress(3, label, sum(done) / jobs)

    progress(3, "Cutting shorts and reframing to 9:16", 0.0)

    def cut_short(i: int, src: Source, clip: Clip) -> dict:
        fname = f"short_{i:02d}_{slug(clip.title)}.mp4"
        dest = out / fname
        spans = clip.spans
        framing = opts.framing
        track = None
        zooms = None
        if src.speech or framing == "face":
            if framing != "center" and framing != "fit":
                track = src.track()
                if not track.found:
                    framing = "center"
        if src.speech and opts.zoom_cuts and len(spans) > 1:
            zooms = punch_ins(spans)
        ass = None
        hook = clip.overlay if opts.hook_title else ""
        if (opts.captions and src.speech) or hook:
            ass = dest.with_suffix(".ass")
            words = edit_words([w for s in src.segments for w in s.words], spans) if opts.captions and src.speech else []
            write_captions(words, None, ass, style=style, hook=hook, size=vert)
        cut = _cutaways(clip.photos, spans, photos, src.work, vert, cover=True)
        with reporting(lambda f: bump(i - 1, f), clip.seconds):
            render_edit(src.video, spans, dest, vert, framing=framing, zooms=zooms, track=track, ass=ass,
                        cutaways=cut, workdir=src.work)
        if music and not src.speech:
            _with_music(dest, music)
        bump(i - 1, 1.0)
        return {
            "id": f"s{i}", "kind": "Short", "file": fname, "seconds": round(clip.seconds, 1),
            "start": round(clip.start, 2), "end": round(clip.end, 2), "source": src.name,
            "source_index": sources.index(src),
            "title": clip.title, "caption": clip.hook, "reason": clip.reason, "picker": src.plan_source,
            "score": round(clip.score, 1), "hook": clip.overlay, "cuts": len(spans) - 1,
            "photos": len(cut),
        }

    if picks:
        with ThreadPoolExecutor(max_workers=min(workers(), len(picks))) as pool:
            futures = [pool.submit(cut_short, i, src, clip) for i, (src, clip) in enumerate(picks, 1)]
            drafts.extend(f.result() for f in futures)

    if reel:
        k_reel = jobs - 1
        bump(k_reel, 0.0, "Making a highlight reel from all videos")
        bites = reel_bites(sources, opts.max_seconds)
        items: list[tuple[int, object]] = [(s.order, (s, sp)) for s, sp in bites] + [(p.order, p) for p in photos]
        items.sort(key=lambda x: x[0])
        if len(items) >= 2:
            pieces = []
            for k, (_, it) in enumerate(items):
                piece = out / ".work" / f"reel_{k:02d}.mp4"
                bump(k_reel, k / len(items), "Making a highlight reel from all videos")
                if isinstance(it, Photo):
                    render_photo(it.path, 2.5, piece, vert, cover=True, sound=True, k=k)
                else:
                    src, sp = it
                    ass = None
                    if opts.captions and src.speech:
                        ass = piece.with_suffix(".ass")
                        words = edit_words([w for s in src.segments for w in s.words], sp)
                        write_captions(words, None, ass, style=style, size=vert)
                    framing = opts.framing
                    track = src.track() if framing == "face" else None
                    if track is not None and not track.found:
                        framing = "center"
                    render_edit(src.video, sp, piece, vert, framing=framing, track=track, ass=ass, fps=30,
                                workdir=out / ".work")
                pieces.append(piece)
            join(pieces, out / "reel.mp4", out / ".work")
            if music and not any(s.speech for s, _ in bites):
                _with_music(out / "reel.mp4", music)
            secs = sum(b - a for _, sp in bites for a, b in sp) + 2.5 * len(photos)
            names = [it.name if isinstance(it, Photo) else it[0].name for _, it in items]
            drafts.append({
                "id": "reel", "kind": "Short", "file": "reel.mp4", "seconds": round(secs, 1),
                "source": ", ".join(names), "picker": "mix",
                "title": f"Highlights from {len(items)} clips",
                "caption": "", "reason": f"{len(items)} moments, one from each video and photo, in upload order",
            })
        bump(k_reel, 1.0, "Making a highlight reel from all videos")

    if opts.make_longform:
        drafts.append(_longform(sources, photos, out, opts, progress, music))

    pickers = {s.plan_source for s in sources}
    plan_source = pickers.pop() if len(pickers) == 1 else "mix"
    return {"plan_source": plan_source, "duration": round(sum(s.duration for s in sources), 1),
            "videos": [{"name": s.name, "seconds": round(s.duration, 1), "speech": s.speech,
                        "picker": s.plan_source} for s in sources] + [{"name": p.name, "photo": True} for p in photos],
            "elapsed": round(time.time() - t0), "drafts": drafts}


def _longform(sources: list[Source], photos: list[Photo], out: Path, opts: Options, progress, music) -> dict:
    total = len(sources)
    single = total == 1
    progress(4, "Editing the long-form video", 0.0)
    if single:
        size = longform_size(sources[0].video)
    else:
        # GUESS: the compilation takes the shape most of the videos have; the others get blurred bars.
        # Weighted by length, so a long landscape video isn't squeezed into an upright edit by two short clips.
        upright = sum(s.duration for s in sources if s.height > s.width) > sum(s.duration for s in sources) / 2
        size = (1080, 1920) if upright else (1920, 1080)
    parts: list[tuple[int, Path]] = []
    chapters = ""
    steps = total + (0 if single else 1)
    for i, src in enumerate(sources, 1):
        label = _label("Editing the long-form video", i, total)
        dest = out / "longform.mp4" if single else out / ".work" / f"long_{i:02d}.mp4"
        spans = src.keep
        cues = []
        if src.plan:
            for t, p in src.plan.photos:
                if not photos[p].used_long:
                    photos[p].used_long = True
                    cues.append((t, p))
            if single:
                cues = sorted(cues + _spread(photos, src, spans))
                for _, p in cues:
                    photos[p].used_long = True
        cover = False
        cut = _cutaways(cues, spans, photos, src.work, size, cover=cover, seconds=3.0)
        framing = "fit" if not single and abs(src.width / src.height - size[0] / size[1]) > 0.05 else "face"
        track = src.track() if (src.speech and opts.zoom_cuts and framing == "face") else None
        zooms = punch_ins(spans, 1.08, 2.0) if track is not None and track.found else None
        if track is not None and not track.found:
            track = None
        step = lambda f, i=i, label=label: progress(4, label, (i - 1 + f) / steps)
        with reporting(step, sum(b - a for a, b in spans)):
            render_edit(src.video, spans, dest, size, framing=framing if track else ("fit" if framing == "fit" else "center"),
                        zooms=zooms, track=track, cutaways=cut, fps=None if single else 30, workdir=src.work)
        if single and src.plan and src.plan.chapters:
            chapters = chapters_text(src.plan.chapters, spans, sum(b - a for a, b in spans))
        parts.append((src.order, dest))
    if not single:
        for p in photos:
            if not p.used_long:
                piece = out / ".work" / f"long_photo_{p.order:02d}.mp4"
                render_photo(p.path, 3.0, piece, size, cover=False, sound=True, k=p.order)
                parts.append((p.order, piece))
        parts.sort()
        progress(4, "Joining the videos into one", total / steps)
        with reporting(lambda f: progress(4, "Joining the videos into one", (total + f) / steps),
                       sum(b - a for s in sources for a, b in s.keep)):
            join([p for _, p in parts], out / "longform.mp4", out / ".work")
    if music and not any(s.speech for s in sources):
        _with_music(out / "longform.mp4", music)
    raw = sum(s.duration for s in sources)
    kept = sum(b - a for s in sources for a, b in s.keep)
    what = []
    if any(s.speech for s in sources):
        what.append("pauses, filler words" + (", retakes and false starts" if any(s.plan and s.plan.drop_sentences
                                                                                  for s in sources) else ""))
    if any(not s.speech for s in sources):
        what.append("dark or uneventful stretches")
    first = sources[0]
    title = (first.longform_title if single and first.longform_title else
             Path(first.name).stem if single else f"{Path(first.name).stem} and {total - 1} more")
    used = sum(1 for p in photos if p.used_long)
    return {
        "id": "long", "kind": "Long-form", "file": "longform.mp4", "seconds": round(kept, 1),
        "source": ", ".join(s.name for s in sources), "picker": "mix" if not single else first.plan_source,
        "title": title,
        "caption": (f"{total} videos joined. " if not single else "")
                   + f"Cut from {_mins(raw)} of raw footage to {_mins(kept)} "
                   f"({100 * (1 - kept / raw):.0f}% removed: {' and '.join(what)})."
                   + (f" {used} photo{'s' if used != 1 else ''} worked in." if used else ""),
        "reason": "", "chapters": chapters,
    }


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
