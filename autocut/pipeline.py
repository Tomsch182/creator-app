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
- a highlight reel: one vertical short with a few seconds from each video and photo;
- one long-form compilation: every video trimmed and joined.
Both run in the order Claude finds best (story, energy, what belongs together), not the upload order.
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
                     reporting, write_captions, _ass_time)
from .transcribe import Segment, Sentence, load_wav, transcribe
from .highlights import tighten, _all_words, _word_index
from . import cancel, dedup, see, visual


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
    music: bool = False         # background music (the app adds it after cutting, see autocut/music.py)
    music_where: str = "all"    # all = under every video (ducked under talking) | silent = only clips without talking
    music_source: str = "auto"  # auto = built-in library, matched to each clip's mood | mine = the track in Settings
    music_level: str = ""       # older setting (low | medium | high); music_volume wins
    music_volume: int = 20      # 1-100: how loud the music sits under the video's own sound
    cap_style: str = "bold"     # bold | karaoke | clean | minimal
    cap_pos: str = "lower"      # lower | middle | top
    cap_words: int = 3          # words on screen at once
    cap_color: str = "#FACC15"  # colour of the word being said
    framing: str = "face"       # wide video into 9:16: face | center | fit
    hook_title: bool = False    # big hook text on the first seconds of each short
    zoom_cuts: bool = True      # alternate punch-in framing at jump cuts
    edit_style: str = "natural"  # long-form trimming: tight | natural | light
    long_max: float = 0         # longest long-form in seconds (0 = keep everything usable)
    teasers: int = 0            # promo shorts per long-form that end on a hook and point to the full video
    cta: str = ""               # call to action on the teasers' end card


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
    """Enough speech to cut around? GUESS: at least 8 words, spoken over a quarter of the video. Below that, a few
    shouted words over action footage shouldn't decide the edit."""
    ws = [w for s in segments for w in s.words]
    # Time actually spent talking, from the words (a whisper segment can stretch over a long silent gap: "that's
    # third, ... fifth" across 10 s of motorbikes is not a talking video).
    spoken, last = 0.0, -1.0
    for w in ws:
        a, b = max(w.start, last), w.end
        if b > a:
            spoken += b - a
            last = b
    return len(ws) >= 8 and spoken >= 0.25 * duration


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
    best: list[tuple[float, float]] = field(default_factory=list)   # strongest few seconds (Claude), for the reel
    summary: str = ""        # what Claude saw in a video without talking
    order_note: str = ""     # why the videos run in the order they do
    longform_title: str = ""
    note: str = ""           # why Claude wasn't used for this video, if it wasn't
    plan: Plan | None = None
    order: int = 0           # position in the upload (photos included)
    trimmed: bool = False    # the long-form left out stretches to fit the length setting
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


# Editing style -> how the long-form is trimmed. GUESS on the numbers; "natural" is what the app always did.
#   max_pause: pauses longer than this become a cut; keep_pause: how much of the pause stays;
#   fillers: drop stand-alone "ähm"s; dead: silent footage keeps calm stretches shorter than this.
EDIT_STYLES = {
    "tight": {"max_pause": 0.3, "keep_pause": 0.12, "fillers": True, "dead": 1.5},
    "natural": {"max_pause": 0.5, "keep_pause": 0.2, "fillers": True, "dead": 3.0},
    "light": {"max_pause": 1.2, "keep_pause": 0.45, "fillers": False, "dead": 6.0},
}


def edit_style(opts: Options) -> dict:
    return EDIT_STYLES.get(opts.edit_style, EDIT_STYLES["natural"])


def longform_spans(sents: list[Sentence], drop: set[int], duration: float,
                   style: dict | None = None) -> list[tuple[float, float]]:
    """Everything that's kept, sentence runs at a time: dropped sentences go, long pauses shrink, stand-alone
    fillers go (all per the editing style). A bit more breathing room than in shorts."""
    style = style or EDIT_STYLES["natural"]
    words = _all_words(sents)
    idx = _word_index(words)
    spans: list[tuple[float, float]] = []
    run: list[Sentence] = []

    def flush():
        if run:
            spans.extend(tighten(words, idx[id(run[0].words[0])], idx[id(run[-1].words[-1])],
                                 max_pause=style["max_pause"], keep_pause=style["keep_pause"],
                                 drop_fillers=style["fillers"], duration=duration))
            run.clear()

    for s in sents:
        if s.id in drop:
            flush()
        else:
            run.append(s)
    flush()
    return merge_spans(spans)


def analyse(src: Source, opts: Options, n: int, photos: list[Photo], context: str = "") -> None:
    if talking(src.segments, src.duration):
        src.speech = True
        # Claude also sees the picture (fewer frames than for silent videos: the words carry most of it).
        frames = see.video_sheets(src.video, src.width, src.height, src.duration, 24 if src.duration <= 300 else 36,
                                  src.work / "see")
        plan = make_plan(src.segments, max(n, 1), opts.min_seconds, opts.max_seconds, src.duration,
                         [p.path for p in photos][:12], sheets=frames,
                         frame_step=see.sample_times(src.duration, 24 if src.duration <= 300 else 36)[0])
        src.plan = plan
        src.plan_source = plan.source
        src.shorts = plan.shorts
        src.keep = longform_spans(plan.sentences, set(plan.drop_sentences), src.duration, edit_style(opts))
        src.longform_title = plan.longform_title if plan.longform_title != "Untitled" else ""
        return
    wav = src.work / "audio.wav"
    samples = load_wav(wav) if wav.exists() else None
    act = visual.analyse(src.video, samples, src.duration)
    src.activity = act
    keep = visual.keep_active(act, max_dead=edit_style(opts)["dead"])
    try:
        words = " ".join(f"{w.start:.1f} {w.text.strip()}" for s in src.segments for w in s.words)[:1500]
        seen = see.plan_silent(src.video, src.name, src.width, src.height, src.duration, act, max(n, 1),
                               opts.min_seconds, opts.max_seconds, src.work / "see", words=words,
                               context=context, language=opts.language or "the creator's language (English if unsure)")
        src.plan_source = "claude"
        src.shorts = seen["shorts"]
        src.best = seen["best"]
        src.summary = seen["summary"]
        src.longform_title = seen["title"]
        src.keep = see.subtract(keep, seen["drop"]) or keep
        return
    except cancel.Cancelled:
        raise
    except Exception as e:  # no key, no network, no frames: pick by motion and sound
        src.note = f"{type(e).__name__}: {e}"[:300]
        print(f"Claude couldn't watch {src.name} ({src.note}); picking by motion and sound.")
    src.plan_source = "visual"
    stem = Path(src.name).stem
    for k, (a, b, score) in enumerate(visual.best_windows(act, _silent_length(opts), max(n, 1), min_len=5), 1):
        src.shorts.append(Clip(a, b, f"{stem} highlight {k}" if n > 1 else f"{stem} highlight",
                               "", f"no talking: the liveliest {b - a:.0f} s (motion, scene changes, sound; "
                                   f"score {score:.2f})", score=score))
    src.keep = keep


WEAK = 5.0   # GUESS: a Claude score (1-10) below this isn't worth posting, unless nothing better exists


def running_order(sources: list[Source], photos: list[Photo]) -> str:
    """The upload order means nothing: Claude decides the order of the reel and the long-form (story, energy,
    what belongs together). Without Claude: by recording time when every video has one, else as uploaded.
    Rewrites .order on sources and photos; returns why (also kept in plan.json)."""
    vids = []
    for i, s in enumerate(sources, 1):
        if s.speech and s.plan and s.plan.sentences:
            about = (s.longform_title + ". " if s.longform_title else "") + "Opens: \"" + \
                " ".join(x.text for x in s.plan.sentences[:3])[:300] + "\" Ends: \"" + \
                " ".join(x.text for x in s.plan.sentences[-2:])[:200] + "\""
        else:
            about = s.summary
        vids.append({"label": f"V{i}", "name": s.name, "seconds": s.duration, "talking": s.speech,
                     "recorded": see.recorded_at(s.video), "about": about, "video": s.video,
                     "width": s.width, "height": s.height, "src": s})
    phs = [{"label": f"P{j}", "name": p.name, "path": p.path, "photo": p} for j, p in enumerate(photos, 1)]
    by_label = {v["label"]: v["src"] for v in vids} | {p["label"]: p["photo"] for p in phs}
    try:
        order, why = see.arrange(vids, phs)
    except cancel.Cancelled:
        raise
    except Exception as e:
        print(f"Claude couldn't choose the running order ({type(e).__name__}: {e}); using recording times.")
        if all(v["recorded"] for v in vids) and not phs:
            order = [v["label"] for v in sorted(vids, key=lambda v: v["recorded"])]
            why = "in the order they were recorded"
        else:
            return "as uploaded"
    for k, label in enumerate(order):
        by_label[label].order = k
    print("Running order:", " ".join(order), "-", why)
    sources[0].order_note = why
    return why


def drop_repeats(sources: list[Source]) -> dict:
    """Uploads that share footage (a phone's highlight video next to its clips, a clip sent twice): only the best
    short of a moment is kept, and the long-form shows each moment once (the shorter video gives way, then it's
    left out if nothing else remains). Returns the matches per pair of videos (i, j), for the reel."""
    with ThreadPoolExecutor(max_workers=min(len(sources), 4)) as pool:
        prints = list(pool.map(lambda s: dedup.fingerprints(s.video, s.work / "prints8.npy"), sources))
    m: dict = {}
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            found = dedup.matches(prints[i], prints[j])
            print(f"Repeat check {sources[i].name} / {sources[j].name}: closest {dedup.min_distance(prints[i], prints[j]):.2f}, "
                  f"{sum(b - a for a, b, _, _ in found):.1f} s shared")
            if found:
                m[(i, j)] = found
                # Seen from the other video too, sample by sample (a compilation may trim or reorder the copy, so
                # turning the first list around would miss parts).
                m[(j, i)] = dedup.matches(prints[j], prints[i]) or [(c, d, a, b) for a, b, c, d in found]
    if not m:
        return m
    # Shorts: best first; one that mostly shows the same footage as a better one goes.
    cands = sorted(((c.score, i, k, c) for i, s in enumerate(sources) for k, c in enumerate(s.shorts)),
                   key=lambda x: (-x[0], x[1], x[2]))
    kept: list[tuple[int, Clip]] = []
    for _, i, _, c in cands:
        if any(j != i and (i, j) in m and
               dedup.shared(c.spans, d.spans, m[(i, j)]) >= 0.4 * min(c.seconds, d.seconds) for j, d in kept):
            print(f"Left out short '{c.title}' from {sources[i].name}: same footage as a better one")
            continue
        kept.append((i, c))
    for i, s in enumerate(sources):
        ids = {id(c) for j, c in kept if j == i}
        s.shorts = [c for c in s.shorts if id(c) in ids]
    # Long-form: the shorter video loses the shared stretch (videos with talking are left alone: cutting them
    # mid-sentence would be worse than a repeat).
    for (i, j), found in m.items():
        a, b = sources[i], sources[j]
        if a.speech or (a.duration, -i) > (b.duration, -j):
            continue
        before = sum(y - x for x, y in a.keep)
        a.keep = dedup.subtract(a.keep, [(x, y) for x, y, _, _ in found])
        if sum(y - x for x, y in a.keep) < 2.0:
            a.keep = []
        print(f"Long-form: {a.name} gives way to {b.name} ({before - sum(y - x for x, y in a.keep):.1f} s repeated)")
    return m


def pick_round_robin(sources: list[Source], n: int) -> list[tuple[Source, Clip]]:
    """Up to n shorts overall, taking each video's best pick in turn so every video gets a chance. When Claude
    scored the moments, the strongest videos go first and weak moments are left out (a short is only made from a
    weak moment when there is nothing else at all)."""
    out: list[tuple[Source, Clip]] = []
    scored = [s for s in sources if s.plan_source == "claude" and s.shorts]
    if scored and len(scored) == len([s for s in sources if s.shorts]):
        order = sorted(sources, key=lambda s: -(s.shorts[0].score if s.shorts else 0))
        queues = [[c for c in s.shorts if c.score >= WEAK] for s in order]
        if not any(queues):
            best = max(scored, key=lambda s: s.shorts[0].score)
            return [(best, best.shorts[0])][:n]
        while len(out) < n and any(queues):
            for s, q in zip(order, queues):
                if q and len(out) < n:
                    out.append((s, q.pop(0)))
        return out
    queues = [list(s.shorts) for s in sources]
    while len(out) < n and any(queues):
        for s, q in zip(sources, queues):
            if q and len(out) < n:
                out.append((s, q.pop(0)))
    return out


def reel_bites(sources: list[Source], max_total: float,
               repeats: dict | None = None) -> list[tuple[Source, list[tuple[float, float]]]]:
    """A few seconds from each video for the highlight reel (in running order): for talking videos the opening
    sentences of their best moment (whole sentences, 3-8 s), for the others their liveliest stretch."""
    per = min(6.0, max(2.5, max_total / max(len(sources), 1)))
    per_silent = min(4.0, per)   # GUESS: action bites work shorter; a static stretch in a reel drags fast
    bites = []
    total = 0.0
    for s in sorted(sources, key=lambda s: s.order):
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
        elif s.best:
            # Claude's strongest few seconds, trimmed to this video's share of the reel; skipping any that another
            # video already showed in the reel.
            take = []
            i = sources.index(s)
            for a, b in s.best:
                t = see.trim_dead([(a, b)], s.activity, max_trim=2.0)
                t = [(t[0][0], min(t[0][1], t[0][0] + per_silent))] if t else []
                if not t:
                    continue
                if not any((i, sources.index(o)) in (repeats or {}) and
                           dedup.shared(t, sp, repeats[(i, sources.index(o))]) > 0.5 for o, sp in bites):
                    take = t
                    break
            if not take:
                continue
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
    # 4K phone footage spends most of its time in cropping and scaling on the processor, which a single ffmpeg
    # doesn't spread over many cores; several renders side by side use a 12-core CPU much better.
    return max(1, min(6, cpus // 4)) if gpu_encoder() else (max(1, min(4, cpus // 6)) if cpus >= 8 else 1)


def run_many(videos: list[tuple[Path, str]], out: Path, opts: Options,
             progress: Callable[..., None] = _noop, music: Path | None = None) -> dict:
    """videos: (file, original name) in the order they should appear; photos may be among them. Returns a manifest:
    {plan_source, duration, drafts: [...]}. Also writes out/plan.json."""
    t0 = time.time()
    timings: dict[str, float] = {}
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

    timings["transcribe"] = round(time.time() - t0, 1)
    n = opts.shorts if opts.make_shorts else 0

    # Face paths are needed by every render; work them out (decoding on the graphics card) while Claude reads the
    # transcripts, rather than one after the other.
    pool = ThreadPoolExecutor(max_workers=max(workers(), 2))
    tracks = [pool.submit(src.track) for src in sources
              if opts.framing == "face" or (opts.make_longform and opts.zoom_cuts and src.speech)]

    t1 = time.time()
    done_n = [0]
    plock = threading.Lock()
    label2 = "Finding the strongest moments" + (f" in {total} videos" if total > 1 else "")
    progress(2, label2, 0.0 if total > 1 else None)

    # Promo teasers come from the next-best moments after the shorts, so ask for that many more.
    extra = max(0, int(opts.teasers or 0)) if opts.make_longform else 0

    def pick(src: Source):
        ctx = f", video {sources.index(src) + 1} of {total} filmed the same day" if total > 1 else ""
        analyse(src, opts, n + extra, photos, ctx)
        with plock:
            done_n[0] += 1
            if total > 1:
                progress(2, label2, done_n[0] / total)

    with ThreadPoolExecutor(max_workers=min(total, 6)) as apool:   # Claude calls run side by side
        for f in [apool.submit(pick, s) for s in sources]:
            f.result()
    if total + len(photos) > 1 and (opts.make_longform or (n and opts.combine)):
        progress(2, "Working out the best running order", None)
        running_order(sources, photos)
    repeats = drop_repeats(sources) if total > 1 else {}
    timings["pick"] = round(time.time() - t1, 1)
    (out / "plan.json").write_text(json.dumps([
        {"name": s.name, "speech": s.speech, "picker": s.plan_source, "keep": s.keep, "order": s.order,
         "order_note": s.order_note,
         "note": s.plan.note if s.plan else s.note, "summary": s.summary, "best": s.best,
         "drop_sentences": s.plan.drop_sentences if s.plan else [],
         "sentences": [{"id": x.id, "start": round(x.start, 2), "end": round(x.end, 2), "text": x.text}
                       for x in (s.plan.sentences if s.plan else [])],
         "shorts": [asdict(c) for c in s.shorts]} for s in sources], indent=2, ensure_ascii=False), encoding="utf-8")

    style = CaptionStyle(opts.cap_style, opts.cap_pos, int(opts.cap_words or 3), opts.cap_color)
    vert = (1080, 1920)
    picks = pick_round_robin(sources, n)
    teaser_picks = pick_teasers(sources, picks, extra)
    reel = (total + len(photos) > 1) and n and opts.combine and (total > 1 or photos)

    # Everything that gets rendered goes into one queue: shorts, reel pieces and long-form parts are cut side by side
    # (longest first), then the reel and the long-form are joined.
    tasks: list[tuple[float, Callable[[], object]]] = []
    t2 = time.time()
    for f in tracks:
        f.result()
    timings["faces"] = round(time.time() - t1, 1)

    def short_task(i: int, src: Source, clip: Clip):
        fname = f"short_{i:02d}_{slug(clip.title)}.mp4"
        dest = out / fname
        spans = clip.spans
        framing = opts.framing
        track = None
        zooms = None
        if framing == "face":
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
        render_edit(src.video, spans, dest, vert, framing=framing, zooms=zooms, track=track, ass=ass,
                    cutaways=cut, workdir=src.work)
        if music and not src.speech:
            _with_music(dest, music)
        return {
            "id": f"s{i}", "kind": "Short", "file": fname, "seconds": round(clip.seconds, 1),
            "start": round(clip.start, 2), "end": round(clip.end, 2), "source": src.name,
            "source_index": sources.index(src), "speech": bool(src.speech),
            "title": clip.title, "caption": clip.hook, "reason": clip.reason, "picker": src.plan_source,
            "score": round(clip.score, 1), "hook": clip.overlay, "cuts": len(spans) - 1,
            "photos": len(cut),
        }

    short_futs = []
    for i, (src, clip) in enumerate(picks, 1):
        short_futs.append((clip.seconds, lambda i=i, src=src, clip=clip: short_task(i, src, clip)))
    tasks += short_futs

    reel_items: list = []
    reel_pieces: list[Path] = []
    bites = []
    if reel:
        bites = reel_bites(sources, opts.max_seconds, repeats)
        items: list[tuple[int, object]] = [(s.order, (s, sp)) for s, sp in bites] + [(p.order, p) for p in photos]
        items.sort(key=lambda x: x[0])
        if len(items) >= 2:
            reel_items = items
            for k, (_, it) in enumerate(items):
                piece = out / ".work" / f"reel_{k:02d}.mp4"
                reel_pieces.append(piece)

                def reel_task(k=k, it=it, piece=piece):
                    if isinstance(it, Photo):
                        render_photo(it.path, 2.5, piece, vert, cover=True, sound=True, k=k)
                        return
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
                secs = 2.5 if isinstance(it, Photo) else sum(b - a for a, b in it[1])
                tasks.append((secs, reel_task))

    def teaser_task(i: int, src: Source, clip: Clip):
        spans = teaser_spans(clip)
        fname = f"teaser_{i:02d}_{slug(clip.title)}.mp4"
        dest = out / fname
        framing = opts.framing
        track = None
        if framing == "face":
            track = src.track()
            if not track.found:
                framing = "center"
        zooms = punch_ins(spans) if src.speech and opts.zoom_cuts and len(spans) > 1 else None
        ass = dest.with_suffix(".ass")
        words = edit_words([w for s in src.segments for w in s.words], spans) if opts.captions and src.speech else []
        write_captions(words, None, ass, style=style, hook=clip.overlay if opts.hook_title else "", size=vert)
        secs = sum(b - a for a, b in spans)
        end_card(ass, opts.cta or "Full video on my channel", max(secs - 3.0, 0.0), secs + 0.5)
        render_edit(src.video, spans, dest, vert, framing=framing, zooms=zooms, track=track, ass=ass,
                    workdir=src.work)
        if music and not src.speech:
            _with_music(dest, music)
        return {
            "id": f"t{i}", "kind": "Teaser", "promo_for": "long", "file": fname, "seconds": round(secs, 1),
            "start": round(spans[0][0], 2), "end": round(spans[-1][1], 2), "source": src.name,
            "source_index": sources.index(src), "title": clip.title, "speech": bool(src.speech),
            "caption": ((clip.hook + " ") if clip.hook else "") + (opts.cta or ""),
            "reason": "Teaser for the long-form: stops before the payoff and ends on your call to action",
            "picker": src.plan_source, "hook": clip.overlay, "cta": opts.cta,
        }

    first_teaser = len(tasks)
    for i, (src, clip) in enumerate(teaser_picks, 1):
        tasks.append((clip.seconds, lambda i=i, src=src, clip=clip: teaser_task(i, src, clip)))
    n_teasers = len(teaser_picks)

    if opts.make_longform and opts.long_max:
        fit_length(sources, opts, [c for _, c in teaser_picks])
    long_plan = _longform_plan(sources, photos, out, opts) if opts.make_longform else None
    if long_plan:
        tasks += long_plan["tasks"]

    # Progress over all rendering, weighted by seconds of video each task makes.
    weights = [max(w, 0.5) for w, _ in tasks]
    done = [0.0] * len(tasks)
    label3 = "Cutting shorts and reframing to 9:16" if not long_plan else "Cutting shorts and the long-form video"

    def run_task(k: int):
        w, fn = tasks[k]
        def bump(f):
            with plock:
                done[k] = f
                progress(3, label3, sum(d * x for d, x in zip(done, weights)) / sum(weights))
        with reporting(bump, w):
            r = fn()
        bump(1.0)
        return r

    progress(3, label3, 0.0)
    order = sorted(range(len(tasks)), key=lambda k: -tasks[k][0])
    futs = {k: pool.submit(run_task, k) for k in order}
    results = {k: f.result() for k, f in futs.items()}
    pool.shutdown()
    drafts = [results[k] for k in range(len(short_futs))]
    teaser_drafts = [results[k] for k in range(first_teaser, first_teaser + n_teasers)]
    timings["render"] = round(time.time() - t2, 1)

    t3 = time.time()
    if reel_items:
        progress(4, "Joining the highlight reel", None)
        join(reel_pieces, out / "reel.mp4", out / ".work")
        if music and not any(s.speech for s, _ in bites):
            _with_music(out / "reel.mp4", music)
        secs = sum(b - a for _, sp in bites for a, b in sp) + 2.5 * len(photos)
        names = [it.name if isinstance(it, Photo) else it[0].name for _, it in reel_items]
        drafts.append({
            "id": "reel", "kind": "Short", "file": "reel.mp4", "seconds": round(secs, 1),
            "source": ", ".join(names), "picker": "mix", "speech": any(s.speech for s, _ in bites),
            "title": f"Highlights from {len(reel_items)} clips",
            "caption": "", "reason": f"{len(reel_items)} moments from your videos and photos, in the order that flows best",
        })
    if long_plan:
        drafts.append(_longform_finish(long_plan, sources, photos, out, progress, music, opts))
        drafts += teaser_drafts
    timings["join"] = round(time.time() - t3, 1)

    pickers = {s.plan_source for s in sources}
    plan_source = pickers.pop() if len(pickers) == 1 else "mix"
    timings["total"] = round(time.time() - t0, 1)
    print("Timings (s):", timings)
    return {"plan_source": plan_source, "duration": round(sum(s.duration for s in sources), 1),
            "videos": [{"name": s.name, "seconds": round(s.duration, 1), "speech": s.speech,
                        "picker": s.plan_source} for s in sources] + [{"name": p.name, "photo": True} for p in photos],
            "elapsed": round(time.time() - t0), "timings": timings, "drafts": drafts}


def _longform_plan(sources: list[Source], photos: list[Photo], out: Path, opts: Options) -> dict:
    """Decide the long-form edit and return its render tasks (run in the shared queue) plus what finishing needs."""
    total = len(sources)
    single = total == 1
    if single:
        size = longform_size(sources[0].video)
    else:
        # GUESS: the compilation takes the shape most of the videos have; the others get blurred bars.
        # Weighted by length, so a long landscape video isn't squeezed into an upright edit by two short clips.
        upright = sum(s.duration for s in sources if s.height > s.width) > sum(s.duration for s in sources) / 2
        size = (1080, 1920) if upright else (1920, 1080)
    parts: list[tuple[int, Path]] = []
    tasks: list = []
    chapters = ""
    for i, src in enumerate(sources, 1):
        if not src.keep:     # all of it already shown by another video
            continue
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
        framing = "fit" if not single and abs(src.width / src.height - size[0] / size[1]) > 0.05 else "face"

        def task(src=src, spans=spans, dest=dest, cues=cues, framing=framing):
            cut = _cutaways(cues, spans, photos, src.work, size, cover=False, seconds=3.0)
            track = src.track() if (src.speech and opts.zoom_cuts and framing == "face") else None
            if track is not None and not track.found:
                track = None
            zooms = punch_ins(spans, 1.08, 2.0) if track is not None else None
            render_edit(src.video, spans, dest, size,
                        framing=framing if track else ("fit" if framing == "fit" else "center"),
                        zooms=zooms, track=track, cutaways=cut, fps=None if single else 30, workdir=src.work)
        tasks.append((sum(b - a for a, b in spans), task))
        if single and src.plan and src.plan.chapters:
            chapters = chapters_text(src.plan.chapters, spans, sum(b - a for a, b in spans))
        parts.append((src.order, dest))
    if not single:
        for p in photos:
            if not p.used_long:
                piece = out / ".work" / f"long_photo_{p.order:02d}.mp4"
                tasks.append((3.0, lambda p=p, piece=piece: render_photo(p.path, 3.0, piece, size, cover=False,
                                                                         sound=True, k=p.order)))
                parts.append((p.order, piece))
    parts.sort()
    return {"tasks": tasks, "parts": [p for _, p in parts], "single": single, "chapters": chapters}


def _longform_finish(plan: dict, sources: list[Source], photos: list[Photo], out: Path, progress, music,
                     opts: Options | None = None) -> dict:
    total = len(sources)
    single = plan["single"]
    if not single:
        progress(4, "Joining the videos into one", None)
        join(plan["parts"], out / "longform.mp4", out / ".work")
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
        "speech": any(s.speech for s in sources),
        "source": ", ".join(s.name for s in sources), "picker": "mix" if not single else first.plan_source,
        "title": title,
        "caption": (f"{total} videos joined. " if not single else "")
                   + f"Cut from {_mins(raw)} of raw footage to {_mins(kept)} "
                   f"({100 * (1 - kept / raw):.0f}% removed: {' and '.join(what)})."
                   + (f" {used} photo{'s' if used != 1 else ''} worked in." if used else "")
                   + length_note(kept, opts, sources),
        "reason": "", "chapters": plan["chapters"],
    }


# ---------- long-form length ----------

def length_note(kept: float, opts: Options | None, sources: list[Source]) -> str:
    if not opts or not opts.long_max:
        return ""
    if any(getattr(s, "trimmed", 0) for s in sources):
        return f" Shortened to fit your {_mins(opts.long_max)} limit by leaving out the weakest stretches."
    if kept < opts.long_max / 2:
        return f" (Your setting aims for up to {_mins(opts.long_max)}; this footage only had {_mins(kept)} worth keeping.)"
    return ""


def fit_length(sources: list[Source], opts: Options, protect: list[Clip]) -> None:
    """Long-form longer than the creator's limit: leave out the weakest stretches until it fits.
    Talking videos lose whole sentences, sparsest speech first (rambling, long gaps), never the first two sentences or
    anything a teaser shows. Videos without talking lose their calmest stretches. GUESS: density of speech and
    on-screen activity stand in for "interesting" here; Claude doesn't rank every sentence."""
    limit = float(opts.long_max)
    kept = lambda: sum(b - a for s in sources for a, b in s.keep)
    if kept() <= limit:
        return
    guard = [(c.start, c.end) for c in protect]
    cands = []   # (score, source, kind, item)
    for src in sources:
        if src.plan and src.plan.sentences:
            sents = src.plan.sentences
            dropped = set(src.plan.drop_sentences)
            for k, x in enumerate(sents):
                if k < 2 or x.id in dropped or any(a <= x.start < b or a < x.end <= b for a, b in guard):
                    continue
                dur = max(x.end - x.start, 0.3)
                cands.append((len(x.words) / dur, src, "sentence", x))
        elif src.activity is not None:
            sc = src.activity.score
            fps = len(sc) / max(src.activity.duration, 0.1)
            # Long calm-or-lively runs are judged in pieces of up to 4 s, so one long span can still lose its dull part.
            pieces = []
            for a, b in src.keep:
                k = max(1, round((b - a) / 4.0))
                pieces += [(a + (b - a) * i / k, a + (b - a) * (i + 1) / k) for i in range(k)]
            src.keep = pieces
            for a, b in pieces:
                if any(a < gb and ga < b for ga, gb in guard):
                    continue
                seg = sc[int(a * fps):max(int(b * fps), int(a * fps) + 1)]
                cands.append((float(seg.mean()) if len(seg) else 0.0, src, "span", (a, b)))
    cands.sort(key=lambda c: c[0])
    extra_drop: dict[int, set] = {}
    over = kept() - limit
    for score, src, kind, item in cands:
        if over <= 0:
            break
        src.trimmed = True
        if kind == "sentence":
            extra_drop.setdefault(id(src), set()).add(item.id)
            over -= item.end - item.start
        else:
            src.keep = [sp for sp in src.keep if sp != item]
            over -= item[1] - item[0]
    style = edit_style(opts)
    for src in sources:
        if not (src.plan and src.plan.sentences):
            src.keep = merge_spans(src.keep)
        if id(src) in extra_drop:
            src.keep = longform_spans(src.plan.sentences, set(src.plan.drop_sentences) | extra_drop[id(src)],
                                      src.duration, style)


# ---------- promo teasers ----------

def pick_teasers(sources: list[Source], picks: list[tuple[Source, Clip]], n: int) -> list[tuple[Source, Clip]]:
    """The next-best moments the shorts didn't use; if there aren't enough, the best ones again (a teaser is cut
    differently from the short anyway)."""
    if n <= 0:
        return []
    used = {id(c) for _, c in picks}
    left = [[c for c in s.shorts if id(c) not in used] for s in sources]
    out: list[tuple[Source, Clip]] = []
    while len(out) < n and any(left):
        for s, q in zip(sources, left):
            if q and len(out) < n:
                out.append((s, q.pop(0)))
    for s, c in picks:
        if len(out) >= n:
            break
        out.append((s, c))
    return out


def teaser_spans(clip: Clip, max_s: float = 30.0) -> list[tuple[float, float]]:
    """A teaser stops before the payoff: roughly the first 60% of the moment (10-30 s), on a cut, never the end."""
    total = clip.seconds
    target = min(max(0.6 * total, 10.0), max_s)
    keep, got = [], 0.0
    for a, b in clip.spans:
        if got >= target or (keep and got + (b - a) > max_s):
            break
        keep.append((a, b))
        got += b - a
    if len(keep) == len(clip.spans):
        if len(keep) > 1:
            keep = keep[:-1]
        else:
            a, b = keep[0]
            keep = [(a, a + min(b - a, target))]
    return keep


def end_card(ass: Path, text: str, start: float, end: float) -> None:
    """Big boxed call to action in the middle of the picture for the last seconds."""
    text = re.sub(r"[{}\\\n\r]+", " ", text).strip()[:90]
    line = f"Dialogue: 2,{_ass_time(start)},{_ass_time(end)},Hook,,0,0,0,,{{\\an5\\fad(200,0)}}{text}\n"
    with open(ass, "a", encoding="utf-8") as f:
        f.write(line)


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
