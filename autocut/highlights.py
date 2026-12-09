"""Pick the short-clip moments and the bad takes, working on whole sentences.

With Claude (a key in Settings, ANTHROPIC_API_KEY or `ant auth login`) the full transcript, split into numbered
sentences with the pauses between them, is read like an editor would: Claude proposes more candidate shorts than
needed and scores each on hook, payoff, standalone sense and energy. The best-scoring ones that don't overlap win.
Each short may drop sentences inside it (a tangent, a retake) and may open with a "cold open": its strongest line
played first, before the build-up.

Without Claude a heuristic does the same on sentence boundaries: it never starts on "and/but/so", always ends on
the end of a sentence, and prefers dense, lively speech.

Times are always snapped to word edges, into the silence between words, so a cut never clips a syllable.
"""
from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .transcribe import FILLERS, Segment, Sentence, Word, bare, is_filler, sentences
from . import cancel

MODEL = "claude-opus-5-5"


@dataclass
class Clip:
    start: float
    end: float
    title: str
    hook: str
    reason: str
    spans: list[tuple[float, float]] = field(default_factory=list)   # the pieces actually played, in order
    score: float = 0.0
    overlay: str = ""            # short on-screen hook text for the first seconds
    photos: list[tuple[float, int]] = field(default_factory=list)    # (source time, photo index) cutaways

    def __post_init__(self):
        if not self.spans:
            self.spans = [(self.start, self.end)]

    @property
    def seconds(self) -> float:
        return sum(b - a for a, b in self.spans)


@dataclass
class Plan:
    shorts: list[Clip]
    drop_segment_ids: list[int]   # kept for older callers; always empty now (see drop_sentences)
    longform_title: str
    source: str                   # "claude" or "heuristic"
    note: str = ""                # why the heuristic was used, if it was
    sentences: list[Sentence] = field(default_factory=list)
    drop_sentences: list[int] = field(default_factory=list)   # retakes, false starts, mic checks for the long-form
    photos: list[tuple[float, int]] = field(default_factory=list)   # long-form cutaways (source time, photo index)
    chapters: list[tuple[float, str]] = field(default_factory=list)


# ---------- cut points ----------

def _all_words(sents: list[Sentence]) -> list[Word]:
    return [w for s in sents for w in s.words]


def cut_in(words: list[Word], i: int, lead: float = 0.12) -> float:
    """Start just before word i, but never inside the previous word."""
    t = words[i].start - lead
    if i > 0:
        t = max(t, (words[i - 1].end + words[i].start) / 2, words[i - 1].end + 0.02)
    return max(t, 0.0)


def cut_out(words: list[Word], j: int, tail: float = 0.3, duration: float | None = None) -> float:
    """End just after word j (room for the last syllable to ring out), never into the next word."""
    t = words[j].end + tail
    if j + 1 < len(words):
        t = min(t, words[j + 1].start - 0.04, max((words[j].end + words[j + 1].start) / 2, words[j].end + 0.08))
    if duration:
        t = min(t, duration)
    return max(t, words[j].end)


def tighten(words: list[Word], a: int, b: int, max_pause: float = 0.35, keep_pause: float = 0.12,
            drop_fillers: bool = True, duration: float | None = None) -> list[tuple[float, float]]:
    """Words a..b (inclusive) as play spans with long pauses shortened and stand-alone "ähm"s removed: jump cuts."""
    keep = []
    for k in range(a, b + 1):
        w = words[k]
        if drop_fillers and is_filler(w) and a < k < b:
            continue
        keep.append(k)
    if not keep:
        return []
    spans: list[tuple[float, float]] = []
    s0 = cut_in(words, keep[0])
    prev = keep[0]
    for k in keep[1:]:
        gap = words[k].start - words[prev].end
        if gap > max_pause or k != prev + 1:   # a long pause, or a filler word was skipped
            spans.append((s0, min(words[prev].end + keep_pause, words[k].start - 0.02)))
            s0 = max(words[k].start - keep_pause / 2, words[prev].end + 0.02) if k == prev + 1 else cut_in(words, k, 0.06)
        prev = k
    spans.append((s0, cut_out(words, prev, duration=duration)))
    return [(x, y) for x, y in spans if y - x > 0.08]


def _word_index(words: list[Word]) -> dict[int, int]:
    return {id(w): i for i, w in enumerate(words)}


def clip_from_sentences(sents: list[Sentence], first: int, last: int, drop: set[int], cold_open: int | None,
                        duration: float, title: str, hook: str, reason: str, score: float = 0.0,
                        overlay: str = "") -> Clip | None:
    words = _all_words(sents)
    idx = _word_index(words)
    body: list[tuple[float, float]] = []
    run: list[Sentence] = []

    def flush():
        if run:
            body.extend(tighten(words, idx[id(run[0].words[0])], idx[id(run[-1].words[-1])], duration=duration))
            run.clear()

    for s in sents[first:last + 1]:
        if s.id in drop or (cold_open is not None and s.id == cold_open and s.id != first):
            flush()
            continue
        run.append(s)
    flush()
    if not body:
        return None
    spans = body
    if cold_open is not None and first < cold_open <= last and cold_open not in drop:
        s = sents[cold_open]
        spans = tighten(words, idx[id(s.words[0])], idx[id(s.words[-1])], duration=duration) + body
    return Clip(body[0][0], body[-1][1], title, hook, reason, spans=spans, score=score, overlay=overlay)


# ---------- Claude ----------

SCHEMA = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "first_sentence": {"type": "integer"},
                    "last_sentence": {"type": "integer"},
                    "cut_sentences": {"type": "array", "items": {"type": "integer"}},
                    "cold_open_sentence": {"type": "integer"},
                    "hook_score": {"type": "integer"},
                    "payoff_score": {"type": "integer"},
                    "standalone_score": {"type": "integer"},
                    "energy_score": {"type": "integer"},
                    "title": {"type": "string"},
                    "on_screen_hook": {"type": "string"},
                    "reason": {"type": "string"},
                    "photos": {"type": "array", "items": {
                        "type": "object",
                        "properties": {"photo": {"type": "integer"}, "sentence": {"type": "integer"}},
                        "required": ["photo", "sentence"], "additionalProperties": False}},
                },
                "required": ["first_sentence", "last_sentence", "cut_sentences", "cold_open_sentence", "hook_score",
                             "payoff_score", "standalone_score", "energy_score", "title", "on_screen_hook", "reason",
                             "photos"],
                "additionalProperties": False,
            },
        },
        "drop_sentences": {"type": "array", "items": {"type": "integer"}},
        "longform_photos": {"type": "array", "items": {
            "type": "object",
            "properties": {"photo": {"type": "integer"}, "sentence": {"type": "integer"}},
            "required": ["photo", "sentence"], "additionalProperties": False}},
        "chapters": {"type": "array", "items": {
            "type": "object",
            "properties": {"sentence": {"type": "integer"}, "title": {"type": "string"}},
            "required": ["sentence", "title"], "additionalProperties": False}},
        "longform_title": {"type": "string"},
    },
    "required": ["candidates", "drop_sentences", "longform_photos", "chapters", "longform_title"],
    "additionalProperties": False,
}

SYSTEM = """You are a senior short-form video editor. Creators send you raw, self-recorded phone footage, often German, often handheld talking-to-camera. You decide what gets cut, working from a transcript split into numbered sentences and, when given, frames from the video. Write titles and on-screen text in the language the creator speaks."""

PROMPT = """Transcript ({minutes:.1f} minutes). Each line: [sentence number] start-end seconds, (pause before it), text. Words like "ähm"/"um" are fillers.

{transcript}

Tasks:

1. Short-form clips (TikTok, Reels, Shorts). Propose up to {k} candidates; the best {n} will be used. Each is a run of whole sentences, {min_s}-{max_s} seconds after cuts.
   - The first sentence must grab attention on its own within 2 seconds: a bold claim, a question, a surprise, a strong visual moment ("Ich wohne mit drei Schlangen"). Never start on a connector ("und", "also", "aber", "and", "so") or mid-thought.
   - The last sentence must land: a punchline, conclusion or clear end of the thought. Never stop mid-list or just before the answer.
   - cut_sentences: sentences inside the clip to remove because they are a tangent, a retake, a stumble or dead air that the clip is better without. Empty list if none.
   - cold_open_sentence: optionally, one sentence from inside the clip that is the most gripping line and should be played first as a teaser before the clip starts from the beginning. Use -1 for none. Only use it when the payoff line also works out of context.
   - Score each 1-10: hook_score (first 2 seconds), payoff_score (ending), standalone_score (makes sense with no context), energy_score (delivery, pace).
   - title: a catchy post title. on_screen_hook: 2-6 punchy words shown on screen in the first seconds (not a copy of the first sentence).
   - Candidates must not overlap each other.{photo_task}

2. For the full-length edit, list drop_sentences: false starts, repeated takes of the same line (keep only the last good take), "warte, nochmal", mic checks, talking to someone off camera, and stumbles that are immediately corrected. Do not drop content just because it is slow.

3. chapters: 2-6 chapter starts (sentence number + short title) for the full-length video; an empty list if it is under 2 minutes. longform_title: a working title for the full-length video."""

PHOTO_TASK = """
   - The creator also sent {p} photos (numbered 0-{last}, shown above). In each clip's photos list, place any photo that clearly shows what a sentence is talking about: {{photo, sentence}}. It is shown as a 2-3 second cutaway while that sentence plays. Don't force photos that don't fit.

3b. longform_photos: the same for the full-length edit: each photo that fits, at the sentence it illustrates. Use each photo at most once."""


def _plain(text: str) -> str:
    from .see import plain
    return plain(text)


def _fmt(sents: list[Sentence]) -> str:
    return "\n".join(f"[{s.id}] {s.start:.1f}-{s.end:.1f} ({s.pause_before:.1f}s) {s.text}" for s in sents)


def _photo_blocks(photos: list[Path]) -> list[dict]:
    blocks = []
    for i, p in enumerate(photos):
        try:
            data = thumbnail_jpeg(p, 768)
        except Exception:
            continue
        blocks.append({"type": "text", "text": f"Photo {i}:"})
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(data).decode()}})
    return blocks


def thumbnail_jpeg(path: Path, size: int) -> bytes:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)   # applies the EXIF rotation of phone photos
    if img is None:
        raise ValueError(f"can't read {path.name}")
    h, w = img.shape[:2]
    f = size / max(h, w)
    if f < 1:
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


FRAMES_NOTE = """Frames from the video itself: one every {step:.1f} s, 12 per sheet, read left to right, top to bottom, each stamped with its time in seconds. Use them to judge what the viewer sees at each sentence: a strong visual moment (something happening, a reveal, a reaction, the subject close to the camera) makes a better opening than a static shot, and a clip should not open or end on an empty frame or the camera pointing away. The words still decide where cuts go."""


def plan_with_claude(sents: list[Sentence], n: int, min_s: float, max_s: float, duration: float,
                     photos: list[Path] | None = None, key: str | None = None,
                     sheets: list[bytes] | None = None, frame_step: float = 0.0) -> Plan:
    import anthropic

    photos = photos or []
    client = anthropic.Anthropic(max_retries=1, **({"api_key": key} if key else {}))
    k = max(n + 3, round(n * 1.6))
    text = PROMPT.format(minutes=duration / 60, transcript=_fmt(sents), k=k, n=n, min_s=int(min_s), max_s=int(max_s),
                         photo_task=PHOTO_TASK.format(p=len(photos), last=len(photos) - 1) if photos else "")
    content = _photo_blocks(photos)
    if sheets:
        from .see import sheet_blocks
        content += [{"type": "text", "text": FRAMES_NOTE.format(step=frame_step or duration / 24)}]
        content += sheet_blocks(sheets, "Video frames, ")
    content += [{"type": "text", "text": text}]
    live: dict = {}

    def ask():
        with client.messages.stream(
            model=MODEL,
            max_tokens=64000,
            system=SYSTEM,
            thinking={"type": "adaptive"},
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": content}],
        ) as stream:
            live["stream"] = stream
            return stream.get_final_message()

    # Cancel stops waiting at once and closes the request (no need to wait for Claude to finish).
    msg = cancel.interruptible(ask, lambda: live["stream"].close() if "stream" in live else None)
    if msg.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined: {msg.stop_details}")
    data = json.loads(next(b.text for b in msg.content if b.type == "text"))
    by_id = {s.id: s for s in sents}

    def photo_cues(items) -> list[tuple[float, int]]:
        out, used = [], set()
        for c in items:
            s, p = by_id.get(c["sentence"]), c["photo"]
            if s and 0 <= p < len(photos) and p not in used:
                out.append((s.start, p))
                used.add(p)
        return sorted(out)

    shorts = []
    for c in data["candidates"]:
        a, b = c["first_sentence"], c["last_sentence"]
        if a not in by_id or b not in by_id or b < a:
            continue
        drop = {i for i in c["cut_sentences"] if a < i < b}
        cold = c["cold_open_sentence"] if a < c["cold_open_sentence"] <= b else None
        score = (0.35 * c["hook_score"] + 0.25 * c["payoff_score"] + 0.25 * c["standalone_score"]
                 + 0.15 * c["energy_score"])
        clip = clip_from_sentences(sents, a, b, drop, cold, duration, c["title"],
                                   sents[cold if cold is not None else a].text, c["reason"], score, _plain(c["on_screen_hook"]))
        if clip is None:
            continue
        clip = fit_length(clip, sents, a, b, drop, cold, min_s, max_s, duration,
                          [(x.start, x.end) for x in shorts])
        if clip is None:
            continue
        clip.photos = [(t, p) for t, p in photo_cues(c["photos"]) if clip.start <= t <= clip.end]
        shorts.append(clip)
    chapters = [(by_id[c["sentence"]].start, c["title"]) for c in data["chapters"] if c["sentence"] in by_id]
    return Plan(pick_best(shorts, n), [], data["longform_title"], "claude", sentences=sents,
                drop_sentences=[i for i in data["drop_sentences"] if i in by_id],
                photos=photo_cues(data["longform_photos"]), chapters=sorted(chapters))


def fit_length(clip: Clip, sents: list[Sentence], a: int, b: int, drop: set[int], cold: int | None,
               min_s: float, max_s: float, duration: float, taken: list[tuple[float, float]] | None = None) -> Clip | None:
    """Make the clip fit the creator's length range after the jump cuts: too long, drop whole sentences from the end;
    too short, take in the next sentences (or, failing that, the ones before) while they fit."""
    def rebuild(a2, b2):
        return clip_from_sentences(sents, a2, b2, drop, cold if cold is not None and a2 < cold <= b2 else None,
                                   duration, clip.title, clip.hook, clip.reason, clip.score, clip.overlay)

    def free(c: Clip) -> bool:
        return all(c.end <= x or c.start >= y for x, y in (taken or []))

    while clip.seconds < min_s and b + 1 < len(sents):
        c2 = rebuild(a, b + 1)
        if c2 is None or c2.seconds > max_s or not free(c2):
            break
        clip, b = c2, b + 1
    while clip.seconds < min_s and a > 0 and cold is None:
        c2 = rebuild(a - 1, b)
        if c2 is None or c2.seconds > max_s or not free(c2):
            break
        clip, a = c2, a - 1
    while clip.seconds > max_s * 1.05 and b > a:
        b -= 1
        while b in drop and b > a:
            b -= 1
        c2 = clip_from_sentences(sents, a, b, drop, cold if cold is not None and cold <= b else None, duration,
                                 clip.title, clip.hook, clip.reason, clip.score, clip.overlay)
        if c2 is None:
            return None
        clip = c2
    if clip.seconds < min_s * 0.6:
        return None
    return clip


def pick_best(clips: list[Clip], n: int) -> list[Clip]:
    """Highest score first, no overlaps; returned best-first (the app shows them in that order)."""
    picked: list[Clip] = []
    for c in sorted(clips, key=lambda c: -c.score):
        if all(c.end <= p.start or c.start >= p.end for p in picked):
            picked.append(c)
        if len(picked) == n:
            break
    return picked


# ---------- fallback without Claude ----------

CONNECTORS = {"und", "also", "aber", "oder", "dann", "weil", "denn", "sondern", "and", "but", "so", "or", "because",
              "then", "also", "ja", "genau", "okay", "ok", "yeah"}
HOOKY = re.compile(r"\?|!|\d|\b(warum|wieso|wie|was|nie|niemals|immer|krass|geheim|fehler|why|how|what|never|"
                   r"secret|mistake|best|worst|beste|schlimmste)\b", re.I)


def _sentence_quality(s: Sentence) -> float:
    words = [w for w in s.words if not is_filler(w)]
    if not words:
        return 0.0
    rate = len(words) / max(s.end - s.start, 0.5)
    fillers = len(s.words) - len(words)
    return min(rate / 3.0, 1.2) - 0.15 * fillers + (0.3 if HOOKY.search(s.text) else 0)


def plan_heuristic(sents: list[Sentence], n: int, min_s: float, max_s: float, duration: float) -> Plan:
    """Whole-sentence windows. A good start: doesn't open on a connector, comes after a pause, has a hook word.
    A good end: finishes on . ! ? Score: lively, dense speech with few fillers and few long pauses."""
    target = min(max((min_s + max_s) / 2, min_s), max_s)
    q = [_sentence_quality(s) for s in sents]
    clips = []
    for i, s in enumerate(sents):
        first = bare(s.words[0].text) if s.words else ""
        if first in CONNECTORS or first in FILLERS:
            continue
        start_bonus = (0.4 if HOOKY.search(s.text) else 0) + min(s.pause_before, 1.5) * 0.2
        for j in range(i, len(sents)):
            span = sents[j].end - s.start
            if span > max_s * 1.15:
                break
            if span < min_s or not re.search(r"[.!?…]$", sents[j].words[-1].text):
                continue
            body = sum(q[i:j + 1]) / (j - i + 1)
            fit = 1 - abs(span - target) / max(target, 1) * 0.5
            score = 10 * (0.5 * body + 0.3 * start_bonus + 0.2 * fit)
            clips.append((score, i, j))
    out = []
    for score, i, j in sorted(clips, reverse=True):
        c = clip_from_sentences(sents, i, j, set(), None, duration, sents[i].text[:60], sents[i].text,
                                f"heuristic: whole sentences, lively speech (score {score:.1f})", score)
        if c and c.seconds >= min_s * 0.6 and all(c.end <= p.start or c.start >= p.end for p in out):
            out.append(c)
        if len(out) == n:
            break
    return Plan(out, [], "Untitled", "heuristic", sentences=sents, drop_sentences=detect_retakes(sents))


def detect_retakes(sents: list[Sentence]) -> list[int]:
    """Without Claude: a sentence whose first few words are repeated by the next one (said again within a few
    seconds) is taken to be a false start."""
    drop = []
    for a, b in zip(sents, sents[1:]):
        wa = [bare(w.text) for w in a.words if not is_filler(w)]
        wb = [bare(w.text) for w in b.words if not is_filler(w)]
        k = min(3, len(wa), len(wb))
        if k >= 2 and wa[:k] == wb[:k] and b.start - a.end < 4 and len(wa) <= len(wb) + 2:
            drop.append(a.id)
    return drop


def make_plan(segments: list[Segment], n: int = 3, min_s: float = 20, max_s: float = 60,
              duration: float | None = None, photos: list[Path] | None = None, key: str | None = None,
              sheets: list[bytes] | None = None, frame_step: float = 0.0) -> Plan:
    sents = sentences(segments)
    duration = duration or (segments[-1].end if segments else 0)
    if not sents:
        return Plan([], [], "Untitled", "heuristic", sentences=sents)
    # Credentials can come from the Settings key, ANTHROPIC_API_KEY or an `ant auth login` profile, so just try.
    try:
        return plan_with_claude(sents, n, min_s, max_s, duration, photos, key, sheets, frame_step)
    except Exception as e:  # no credentials, no network, refusal, ...
        note = f"{type(e).__name__}: {e}"[:300]
        print(f"Claude highlight picking unavailable ({note}); using heuristic clip picker.")
        plan = plan_heuristic(sents, n, min_s, max_s, duration)
        plan.note = note
        return plan
