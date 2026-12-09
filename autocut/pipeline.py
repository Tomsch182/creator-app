"""One run of the cutter: raw video in, shorts + long-form + a manifest out.

Used by both the command line (`python -m autocut`) and the local app (`python -m autocut.server`).
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .highlights import make_plan
from .render import keep_intervals, probe, render_longform, render_short
from .transcribe import transcribe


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


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "clip"


def _noop(step: int, label: str) -> None:
    pass


def run(video: Path, out: Path, opts: Options, progress: Callable[[int, str], None] = _noop,
        name: str | None = None) -> dict:
    """Returns a manifest dict: {plan_source, duration, drafts: [...]}. Also writes out/plan.json."""
    work = out / ".work"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    try:
        _, _, duration = probe(video)
    except (subprocess.CalledProcessError, KeyError, IndexError, ValueError):
        raise RuntimeError("Couldn't read this video. It may be damaged or only partly copied; "
                           "try exporting it again as MP4 or MOV.") from None

    progress(1, "Transcribing")
    segments = transcribe(video, work, opts.whisper_model, opts.language)
    if not segments:
        raise RuntimeError("No speech found in this video, so there is nothing to cut around.")

    progress(2, "Finding the strongest moments")
    n = opts.shorts if opts.make_shorts else 0
    plan = make_plan(segments, max(n, 1), opts.min_seconds, opts.max_seconds)
    if not opts.make_shorts:
        plan.shorts = []
    (out / "plan.json").write_text(json.dumps(asdict(plan), indent=2))

    drafts = []
    progress(3, "Cutting shorts and reframing to 9:16")
    for i, clip in enumerate(plan.shorts, 1):
        fname = f"short_{i:02d}_{slug(clip.title)}.mp4"
        render_short(video, clip, segments, out / fname, captions=opts.captions)
        drafts.append({
            "id": f"s{i}", "kind": "Short", "file": fname, "seconds": round(clip.end - clip.start, 1),
            "start": round(clip.start, 2), "end": round(clip.end, 2),
            "title": clip.title, "caption": clip.hook, "reason": clip.reason,
        })

    if opts.make_longform:
        progress(4, "Editing the long-form video")
        intervals = keep_intervals(segments, set(plan.drop_segment_ids), duration)
        kept = sum(b - a for a, b in intervals)
        render_longform(video, intervals, out / "longform.mp4", work)
        drafts.append({
            "id": "long", "kind": "Long-form", "file": "longform.mp4", "seconds": round(kept, 1),
            "title": plan.longform_title if plan.longform_title != "Untitled" else Path(name or video.name).stem,
            "caption": f"Cut from {duration / 60:.1f} min of raw footage to {kept / 60:.1f} min "
                       f"({100 * (1 - kept / duration):.0f}% removed: pauses"
                       + (", retakes and false starts)." if plan.source == "claude" else ")."),
            "reason": "",
        })

    return {"plan_source": plan.source, "duration": round(duration, 1),
            "elapsed": round(time.time() - t0), "drafts": drafts}
