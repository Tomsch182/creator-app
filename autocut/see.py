"""Let Claude watch the footage: frames on contact sheets, plus how much moves and how loud it is, second by second.

Used two ways:
- Videos with (almost) no talking, such as action, sport, pets or travel, are picked entirely from what Claude sees: it
  proposes shorts made of one or more stretches (so dead air inside a moment is cut out), scores them, writes the
  hook, and marks stretches the long-form is better without (empty frames, lens covered, waiting, shaky pans).
- Talking videos get a few sheets next to their transcript (highlights.py), so a strong visual moment counts too.

Frames are tiled 4 x 3 per image with the time burned in, so one image carries 12 moments and Claude can name times
precisely. Every step falls back quietly: no Claude, no frames -> the motion and sound heuristic in visual.py.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from . import cancel
from .highlights import MODEL, Clip

COLS, ROWS = 4, 3
TILE = 300          # longest side of one frame on a sheet, in px


def sample_times(duration: float, max_frames: int, every: float = 1.0) -> tuple[float, int]:
    """(step, count): one frame every `every` seconds, spread further apart for long videos."""
    step = max(every, duration / max(max_frames, 1))
    return step, max(1, min(max_frames, int(duration / step + 0.999)))


def frames(video: Path, width: int, height: int, duration: float, max_frames: int,
           every: float = 1.0) -> tuple[list[np.ndarray], list[float]]:
    """Small BGR frames at evenly spaced times (decoded on the graphics card when there is one)."""
    from .render import analysis_frames

    step, n = sample_times(duration, max_frames, every)
    f = TILE / max(width, height)
    w, h = max(2, int(width * f) // 2 * 2), max(2, int(height * f) // 2 * 2)
    # One frame at 0 s, then the first frame at least `step` later, and so on: the same on every ffmpeg version
    # (the fps filter's choice of frame has changed between versions). Times are read back with showinfo-free maths:
    # frame i is at i * step, give or take one source frame.
    sel = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{step - 0.02:.3f})'"
    # setpts packs the picked frames back to back, so ffmpeg has no gaps to fill with copies.
    raw = analysis_frames(video, [], f"{sel},setpts=N/FRAME_RATE/TB,scale={w}:{h}", "bgr24")
    size = w * h * 3
    k = min(n, len(raw) // size)
    imgs = [np.frombuffer(raw[i * size:(i + 1) * size], dtype=np.uint8).reshape(h, w, 3) for i in range(k)]
    times = [round(min(step * i, duration), 1) for i in range(k)]
    return imgs, times


def sheets(imgs: list[np.ndarray], times: list[float]) -> list[bytes]:
    """Contact sheets (JPEG): 12 frames each, left to right, top to bottom, each stamped with its time."""
    import cv2

    out = []
    per = COLS * ROWS
    for s in range(0, len(imgs), per):
        chunk = list(zip(imgs[s:s + per], times[s:s + per]))
        h, w = chunk[0][0].shape[:2]
        rows = (len(chunk) + COLS - 1) // COLS
        sheet = np.zeros((rows * (h + 4), COLS * (w + 4), 3), dtype=np.uint8)
        for k, (img, t) in enumerate(chunk):
            y, x = (k // COLS) * (h + 4), (k % COLS) * (w + 4)
            tile = img.copy()
            label = f"{t:.1f}s"
            scale = max(0.5, min(w, h) / 260)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.rectangle(tile, (0, 0), (tw + 10, th + 12), (0, 0, 0), -1)
            cv2.putText(tile, label, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
            sheet[y:y + h, x:x + w] = tile
        ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            out.append(buf.tobytes())
    return out


def sheet_blocks(jpegs: list[bytes], label: str = "") -> list[dict]:
    blocks = []
    for i, data in enumerate(jpegs):
        blocks.append({"type": "text", "text": f"{label}Sheet {i + 1} of {len(jpegs)}:"})
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(data).decode()}})
    return blocks


def video_sheets(video: Path, width: int, height: int, duration: float, max_frames: int,
                 cache: Path | None = None, every: float = 1.0) -> list[bytes]:
    """Contact sheets for a video, kept in cache/ so a re-cut doesn't decode again. [] when anything fails."""
    try:
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            have = sorted(cache.glob(f"sheet_{max_frames}_*.jpg"))
            if have:
                return [p.read_bytes() for p in have]
        imgs, times = frames(video, width, height, duration, max_frames, every)
        out = sheets(imgs, times) if imgs else []
        if cache:
            for i, data in enumerate(out):
                (cache / f"sheet_{max_frames}_{i:02d}.jpg").write_bytes(data)
        return out
    except Exception as e:  # missing ffmpeg/cv2, unreadable video: pick without pictures
        print(f"Couldn't make frames for Claude ({type(e).__name__}: {e})")
        return []


def activity_text(act) -> str:
    """Per second, 0-9: how much the picture moves and how loud it is (relative to the rest of this video), and
    where the camera cuts or jumps. Claude can't hear the video, and frames 1 s apart miss fast action."""
    if act is None or not len(act.motion):
        return "(no activity data)"
    from .visual import FPS

    secs = max(1, int(np.ceil(len(act.motion) / FPS)))

    def per_second(x: np.ndarray) -> str:
        v = [float(x[i * FPS:(i + 1) * FPS].mean()) if len(x[i * FPS:(i + 1) * FPS]) else 0.0 for i in range(secs)]
        return "".join(str(min(9, int(round(a * 9)))) for a in v)

    m, l = per_second(act.motion), per_second(act.loud)
    dark = per_second(act.dark)
    lines = []
    for a in range(0, secs, 30):
        b = min(secs, a + 30)
        lines.append(f"{a:>4}-{b:<4}s motion {m[a:b]}\n            sound  {l[a:b] if act.loud.any() else '-'}"
                     + (f"\n            dark   {dark[a:b]}" if "9" in dark[a:b] else ""))
    cuts = ", ".join(f"{t:.1f}" for t in act.cuts[:60]) or "none"
    return "\n".join(lines) + f"\nScene changes / camera jumps at (s): {cuts}"


# ---------- picking moments in videos without talking ----------

SPAN = {"type": "object", "properties": {"start": {"type": "number"}, "end": {"type": "number"}},
        "required": ["start", "end"], "additionalProperties": False}

SCHEMA = {
    "type": "object",
    "properties": {
        "what_it_shows": {"type": "string"},
        "candidates": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "spans": {"type": "array", "items": SPAN},
                "hook_score": {"type": "integer"},
                "payoff_score": {"type": "integer"},
                "standalone_score": {"type": "integer"},
                "energy_score": {"type": "integer"},
                "title": {"type": "string"},
                "on_screen_hook": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["spans", "hook_score", "payoff_score", "standalone_score", "energy_score", "title",
                         "on_screen_hook", "reason"],
            "additionalProperties": False}},
        "best_seconds": {"type": "array", "items": SPAN},
        "longform_drop": {"type": "array", "items": SPAN},
        "longform_title": {"type": "string"},
    },
    "required": ["what_it_shows", "candidates", "best_seconds", "longform_drop", "longform_title"],
    "additionalProperties": False,
}

SYSTEM = """You are a senior short-form video editor. Creators send you raw, self-recorded phone footage. This video has little or no talking (action, sport, events, animals, travel, B-roll), so you cut it by what happens on screen. You cannot play the video: you get frames sampled from it with their time stamped in the corner, plus a per-second measure of motion and sound. Write titles and on-screen text in {language}."""

PROMPT = """Video "{name}", {duration:.1f} seconds{context}.

Frames: one every {step:.1f} s, 12 per sheet, read left to right, top to bottom. Each frame shows the time it was taken.

Motion and sound per second (0 = calmest in this video, 9 = busiest), and camera jumps:
{activity}
{speech}
Tasks:

1. what_it_shows: one or two sentences on what happens in the video, in order.

2. Short-form clips (TikTok, Reels, Shorts). Propose up to {k} candidates; the best {n} will be used. Each is one or more spans (start/end in seconds, in playing order, normally in time order) that together run {min_s}-{max_s} seconds{short_note}.
   - The very first frame of the first span must already show the action (the rider in frame and close, the crowd mid-cheer): never a second or two of waiting for it to arrive. Open on the strongest visual moment or one that makes people stay: a rider flying past close to the camera, a crash, a jump, a reaction, a reveal. Never open on an empty frame, a pan across nothing, people standing around, or the camera being set up.
   - End on a payoff: the pass, the landing, the finish, the reaction, the laugh. Don't stop mid-action.
   - Use several spans to cut out every dead stretch inside a moment, even short ones of 1-2 s: an empty track between two riders, waiting, someone's back blocking the lens, the camera pointing at the ground. A span starts as the subject enters or the action starts and ends as it leaves or finishes. Each span at least 1.5 s; never cut in the middle of a movement.
   - The last span must end on the payoff itself, not after it: end as the rider leaves the frame or the reaction peaks. Never let a clip trail off onto an empty frame, a random face or a pan across tables.
   - Each candidate should show something different: don't propose two candidates of the same action (the same corner with the same riders) unless they are clearly different moments.
   - Prefer moments where the subject is big and clear in frame over distant specks.
   - Score each 1-10: hook_score (first 2 seconds), payoff_score (ending), standalone_score (makes sense to a stranger), energy_score. Be honest: a calm, empty or blurry stretch scores low.
   - title: a catchy post title based only on what is visible. on_screen_hook: 2-6 punchy words shown on screen in the first seconds (plain text, no emoji). Don't invent names, places or results you can't see.
   - Candidates must not overlap each other.

3. best_seconds: the 1-3 strongest stretches of 2-6 seconds each (for a highlight reel of several videos), best first.

4. longform_drop: stretches the full-length edit is better without: empty or near-black frames, the camera pointing at the ground or a pocket, long waits with nothing happening, accidental recording at the start or end. Keep anything with action or atmosphere. Empty list if none.

5. longform_title: a working title for the full-length video."""


def plain(text: str) -> str:
    """On-screen text without emoji: the caption font has none, so they render as black blobs."""
    import re
    t = re.sub("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D\U000E0000-\U000E007F]", "", text)
    return re.sub(r"\s{2,}", " ", t).strip()


def _spans(items, duration: float, cuts: list[float]) -> list[tuple[float, float]]:
    """Clean Claude's spans: inside the video, at least 1 s, ends moved onto a nearby camera jump, no overlaps."""
    out: list[tuple[float, float]] = []
    for it in items:
        a, b = float(it["start"]), float(it["end"])
        a, b = max(0.0, a), min(duration, b)
        near_a = [c for c in cuts if abs(c - a) <= 0.4]
        near_b = [c for c in cuts if abs(c - b) <= 0.4]
        if near_a:
            a = min(near_a, key=lambda c: abs(c - a))
        if near_b:
            b = min(near_b, key=lambda c: abs(c - b))
        if b - a < 1.0:
            continue
        if any(not (b <= x or a >= y) for x, y in out):
            continue
        out.append((round(a, 2), round(b, 2)))
    return out


def trim_dead(spans: list[tuple[float, float]], act, max_trim: float = 3.0, min_span: float = 1.5,
              level: float = 0.3) -> list[tuple[float, float]]:
    """Shave calm frames (an empty corner before the rider arrives, after they leave) off the start of the first span
    and the end of the last one, up to max_trim seconds each; inner cut points by up to a second. Motion is ranked
    within the video, so "calm" means calm for this footage. GUESS: level 0.3."""
    if act is None or not len(getattr(act, "motion", [])) or not spans:
        return spans
    from .visual import FPS
    mo = act.motion
    n = len(mo)

    def calm(t: float) -> bool:
        k = int(t * FPS)
        return 0 <= k < n and mo[k] < level

    out = []
    for idx, (a, b) in enumerate(spans):
        lim_a = max_trim if idx == 0 else 1.0
        lim_b = max_trim if idx == len(spans) - 1 else 1.0
        a0, b0 = a, b
        while a < a0 + lim_a and b - a > min_span and calm(a):
            a += 1 / FPS
        while b > b0 - lim_b and b - a > min_span and calm(b - 1 / FPS):
            b -= 1 / FPS
        out.append((round(a, 2), round(b, 2)))
    return out


def fit_spans(spans: list[tuple[float, float]], max_s: float) -> list[tuple[float, float]]:
    """Trim from the end until the clip fits the creator's longest length (with a little slack)."""
    out, got = [], 0.0
    for a, b in spans:
        if got + (b - a) > max_s * 1.05:
            rest = max_s - got
            if rest >= 1.5:
                out.append((a, round(a + rest, 2)))
            break
        out.append((a, b))
        got += b - a
    return out


def score(c: dict) -> float:
    return 0.35 * c["hook_score"] + 0.25 * c["payoff_score"] + 0.2 * c["standalone_score"] + 0.2 * c["energy_score"]


def plan_silent(video: Path, name: str, width: int, height: int, duration: float, act, n: int,
                min_s: float, max_s: float, cache: Path | None = None, words: str = "", context: str = "",
                language: str = "the creator's language (English if unsure)",
                key: str | None = None) -> dict:
    """Claude watches a video without (much) talking. Returns {shorts: [Clip], best: [(a, b)], drop: [(a, b)],
    title, summary}. Raises when Claude or the frames aren't available (the caller falls back to visual.py)."""
    import anthropic

    # Twice a second for clips up to a minute (riders cross a frame in 1-2 s), sparser for longer videos.
    every = 0.5 if duration <= 60 else 1.0
    max_frames = 120 if duration <= 60 else 84 if duration <= 300 else 96
    jpegs = video_sheets(video, width, height, duration, max_frames, cache, every)
    if not jpegs:
        raise RuntimeError("no frames")
    step, _ = sample_times(duration, max_frames, every)
    k = max(n + 2, round(n * 1.6))
    short_note = ""
    shortest = min_s * 0.8   # GUESS: a little under the creator's minimum is fine, a 5 s "short" is not
    if duration < shortest:
        short_note = (f" (this video is only {duration:.0f} s, too short for a short of its own: return no "
                      "candidates; best_seconds still matters for the reel)")
        k = 0
    text = PROMPT.format(
        name=name, duration=duration, context=context, step=step, activity=activity_text(act),
        speech=(f"\nThe few words heard (time in s): {words}\n" if words else ""),
        k=k, n=n, min_s=int(min_s), max_s=int(max_s), short_note=short_note)
    client = anthropic.Anthropic(max_retries=1, **({"api_key": key} if key else {}))
    content = sheet_blocks(jpegs) + [{"type": "text", "text": text}]
    live: dict = {}

    def ask():
        with client.messages.stream(
            model=MODEL,
            max_tokens=32000,
            system=SYSTEM.format(language=language),
            thinking={"type": "adaptive"},
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": content}],
        ) as stream:
            live["stream"] = stream
            return stream.get_final_message()

    msg = cancel.interruptible(ask, lambda: live["stream"].close() if "stream" in live else None)
    if msg.stop_reason == "refusal":
        raise RuntimeError("Claude declined")
    data = json.loads(next(b.text for b in msg.content if b.type == "text"))
    cuts = list(getattr(act, "cuts", []) or [])
    clips: list[Clip] = []
    for c in data["candidates"]:
        spans = fit_spans(trim_dead(_spans(c["spans"], duration, cuts), act), max_s)
        if not spans:
            continue
        secs = sum(b - a for a, b in spans)
        if secs < shortest:
            continue
        hook = plain(c["on_screen_hook"])
        clip = Clip(min(a for a, _ in spans), max(b for _, b in spans), c["title"], hook,
                    c["reason"], spans=spans, score=round(score(c), 2), overlay=hook)
        if any(not (clip.end <= x.start or clip.start >= x.end) for x in clips):
            # Overlapping candidates: keep the better one (they arrive in Claude's order, not by score).
            worse = [x for x in clips if not (clip.end <= x.start or clip.start >= x.end)]
            if all(clip.score > x.score for x in worse):
                clips = [x for x in clips if x not in worse]
            else:
                continue
        clips.append(clip)
    clips.sort(key=lambda c: -c.score)
    return {
        "shorts": clips,
        "best": _spans(data["best_seconds"], duration, cuts),
        "drop": _spans(data["longform_drop"], duration, []),
        "title": data["longform_title"].strip(),
        "summary": data["what_it_shows"].strip(),
    }


def subtract(keep: list[tuple[float, float]], drop: list[tuple[float, float]],
             min_piece: float = 1.0) -> list[tuple[float, float]]:
    """keep minus drop; pieces shorter than min_piece go too."""
    out = list(keep)
    for x, y in drop:
        nxt = []
        for a, b in out:
            if y <= a or x >= b:
                nxt.append((a, b))
                continue
            if x > a:
                nxt.append((a, x))
            if y < b:
                nxt.append((y, b))
        out = nxt
    return [(round(a, 2), round(b, 2)) for a, b in out if b - a >= min_piece]


# ---------- running order of several videos and photos ----------

ORDER_SCHEMA = {
    "type": "object",
    "properties": {
        "order": {"type": "array", "items": {"type": "string"}},
        "why": {"type": "string"},
    },
    "required": ["order", "why"],
    "additionalProperties": False,
}

ORDER_PROMPT = """These {n} items were uploaded together and will be joined into one highlight reel and one full-length video. The upload order means nothing: decide the running order that gives the best result to watch.

{items}

Think like an editor: an opening that pulls viewers in (an establishing shot, the arrival, or a strong teaser moment), then a build-up of energy, and a satisfying end (the finish, the result, a celebration, a sunset, a wave goodbye). Keep things that belong together next to each other (the same place, the same scene, a photo with the video it shows). Follow the real sequence of events when it matters for the story (recording times help: a race comes before its podium); otherwise order for flow and rising energy. Talking that refers back to something ("as you just saw") must come after it.

order: every item label exactly once ({labels}). why: one short sentence."""


def recorded_at(video: Path) -> str:
    """The camera's recording time (creation_time tag), '' when unknown."""
    import subprocess
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time", "-of",
                            "default=nw=1:nk=1", str(video)], capture_output=True, text=True, timeout=20)
        return r.stdout.strip()[:19].replace("T", " ")
    except Exception:
        return ""


def _strip(video: Path, width: int, height: int, duration: float) -> bytes | None:
    """Four frames side by side, for telling videos apart."""
    try:
        imgs, times = frames(video, width, height, duration, 4, every=0.5)
        if not imgs:
            return None
        import cv2
        h = min(i.shape[0] for i in imgs)
        row = np.concatenate([i[:h] for i in imgs], axis=1)
        ok, buf = cv2.imencode(".jpg", row, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def arrange(videos: list[dict], photos: list[dict], key: str | None = None) -> tuple[list[str], str]:
    """videos: {label, name, seconds, talking, recorded, about, video, width, height}; photos: {label, name, path}.
    Returns (labels in running order, why). Raises when Claude isn't available."""
    import anthropic
    from .highlights import thumbnail_jpeg

    content: list[dict] = []
    lines = []
    for v in videos:
        lines.append(f"{v['label']}: video, {v['seconds']:.0f} s, {'talking' if v['talking'] else 'no talking'}"
                     + (f", recorded {v['recorded']}" if v.get("recorded") else "") + f". {v.get('about', '')}")
        strip = _strip(v["video"], v["width"], v["height"], v["seconds"])
        content.append({"type": "text", "text": f"{v['label']} (4 frames from start to end):"})
        if strip:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.b64encode(strip).decode()}})
    for p in photos:
        lines.append(f"{p['label']}: photo" + (f", taken {p['recorded']}" if p.get("recorded") else ""))
        try:
            data = thumbnail_jpeg(p["path"], 384)
        except Exception:
            continue
        content.append({"type": "text", "text": f"{p['label']}:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(data).decode()}})
    labels = [v["label"] for v in videos] + [p["label"] for p in photos]
    content.append({"type": "text", "text": ORDER_PROMPT.format(n=len(labels), items="\n".join(lines),
                                                                labels=", ".join(labels))})
    client = anthropic.Anthropic(max_retries=1, **({"api_key": key} if key else {}))
    live: dict = {}

    def ask():
        with client.messages.stream(
            model=MODEL, max_tokens=8000, thinking={"type": "adaptive"},
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": ORDER_SCHEMA}},
            messages=[{"role": "user", "content": content}],
        ) as stream:
            live["stream"] = stream
            return stream.get_final_message()

    msg = cancel.interruptible(ask, lambda: live["stream"].close() if "stream" in live else None)
    data = json.loads(next(b.text for b in msg.content if b.type == "text"))
    seen, order = set(), []
    for x in data["order"]:
        x = x.strip()
        if x in labels and x not in seen:
            order.append(x)
            seen.add(x)
    order += [x for x in labels if x not in seen]   # anything Claude left out goes at the end
    return order, data["why"].strip()
