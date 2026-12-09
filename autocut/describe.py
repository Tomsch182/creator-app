"""Write a title, caption, description and hashtags for each draft, so they can be posted with the video.

Uses Claude when credentials are available (same as the moment picker). Claude gets a few frames from each
finished clip plus what is said in it, so texts describe what is actually on screen. Transcripts that look like
crowd noise or misheard sound (very few words, endless repeats, several scripts mixed) are left out.
Without Claude it builds plain drafts from the transcript: the first sentences become the caption/description, and
the most repeated words become hashtags. Clips without real speech then get no caption rather than invented text.
The review queue says which one was used, and every field stays editable before posting.

Per-platform assembly (what is actually sent to YouTube, Instagram, Facebook, TikTok) lives in compose().
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from . import cancel

MODEL = "claude-opus-5-5"

# Platform limits (Dec 2026). Instagram allows only 5 hashtags per post since Dec 2025.
LIMITS = {
    "youtube_title": 100, "youtube_desc": 5000, "youtube_tags": 15,
    "instagram_caption": 2200, "instagram_tags": 5,
    "facebook_caption": 5000, "facebook_tags": 10,
    "tiktok_caption": 2200, "tiktok_tags": 8,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "drafts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "caption": {"type": "string"},
                    "description": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                    "mood": {"type": "string", "enum": ["upbeat", "chill", "energetic", "funny", "calm", "dramatic"]},
                    "music": {"type": "string"},
                    "music_reason": {"type": "string"},
                },
                "required": ["id", "title", "caption", "description", "hashtags", "mood", "music", "music_reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["drafts"],
    "additionalProperties": False,
}

LANGS = {"en": "English", "de": "German", "es": "Spanish", "fr": "French", "pt": "Portuguese", "it": "Italian",
         "nl": "Dutch", "th": "Thai", "km": "Khmer", "vi": "Vietnamese", "tr": "Turkish", "pl": "Polish"}

PROMPT = """You write the text that goes with a creator's videos when they are posted. Below are the videos cut from today's raw footage. For each one you get frames sampled evenly from the finished clip, in order, and the speech recognised in it.

Base every text on what the frames show: the activity, the place, the event, the people and the mood. Read signs and banners only when they are clearly legible. The recognised speech is a hint only: use it when it is real talk that fits the pictures. Speech marked UNRELIABLE is crowd noise, engines, music or misheard sound: ignore it completely, never quote it, never build a joke or theme on it. Don't guess names, places or results the frames and real speech don't show.

For each video write, {language}:
- title: for YouTube and Facebook. Specific and curiosity-raising, at most 70 characters, no hashtags, no ALL CAPS, at most one emoji.
- caption: for Instagram Reels, TikTok and Facebook. 1-2 short sentences (under 220 characters) that hook the viewer and match what the clip actually says. No hashtags in it.
- description: for YouTube. For a Short: 1-2 sentences. For a long-form video: 2-4 short paragraphs; the first 150 characters must say what the viewer gets. No hashtags in it, no invented links, chapters or timestamps.
- hashtags: 3-5 tags without the # sign, no spaces. Specific to the topic, one broader one is fine, no generic filler like fyp/viral. Use the creator's usual language.
- mood: the overall feel, judged from the pictures and the talk: upbeat (happy, bright, feel-good), chill (relaxed talk, vlog, lifestyle), energetic (sport, action, fast-paced, hype), funny (playful, silly, comedy), calm (quiet, warm, reflective, nature) or dramatic (tense, suspense, serious, big reveal).
- music: the id of the background track from the list below that fits this video best, or "none". It plays quietly under the video's own sound. Match it to what actually happens on screen and its energy: how fast things move from frame to frame, how lively the people and the scene are, how serious or light the talk is. A race or a crowd party needs drive; a calm walk or a quiet talk needs something soft; a funny moment can take something playful. Only pick a game-like or chiptune track when the video is about games or is deliberately silly. Say "none" when the video's own sound should carry it alone: someone playing or singing music, music already playing loudly in the scene, sound that is the point (engines, nature, ASMR, a crowd chant), or a serious or emotional talk where music would feel wrong. Give different videos in this batch different tracks where several fit.
- music_reason: a few words on why that track (or why none), e.g. "fast bike action, needs drive".
{tracks}

Write in the creator's own voice (first person), not as a marketer. All text uses one language and its normal script; no words from other languages unless they are names.
{voice}
Videos:
{videos}"""


# ---------- transcripts ----------

def _load_segments(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def transcripts(job_dir: Path) -> dict[int | None, list[dict]]:
    """{None: segments} for a one-video job (.work/transcript.json), {i: segments} per video otherwise
    (.work/v01/transcript.json is source index 0)."""
    work = job_dir / ".work"
    out: dict[int | None, list[dict]] = {}
    if (work / "transcript.json").exists():
        out[None] = _load_segments(work / "transcript.json")
    for p in sorted(work.glob("v[0-9][0-9]/transcript.json")):
        out[int(p.parent.name[1:]) - 1] = _load_segments(p)
    return out


def draft_text(draft: dict, trans: dict[int | None, list[dict]], max_chars: int = 12000) -> str:
    """What is said in this draft: the clip's own time span when we know it, else everything."""
    idx = draft.get("source_index")
    segs = trans.get(idx) if idx is not None else None
    if segs is None and len(trans) == 1:
        segs = next(iter(trans.values()))
    if segs is not None and draft.get("start") is not None and draft.get("end") is not None:
        a, b = float(draft["start"]), float(draft["end"])
        text = " ".join(s["text"] for s in segs if s["end"] > a and s["start"] < b)
    elif segs is not None:
        text = " ".join(s["text"] for s in segs)
    else:
        # A reel or long-form made from several videos: keep only the videos whose speech looks real, so crowd
        # noise in one clip doesn't drown out real talk in another.
        parts = []
        for v in trans.values():
            t = " ".join(s["text"] for s in v)
            span = (v[-1]["end"] - v[0]["start"]) if v else 0
            if t and not speech_problem(t, span, None):
                parts.append(t)
        text = " ".join(parts)
    text = " ".join(text.split())
    return text[:max_chars]


# ---------- is the speech real? ----------

_SCRIPTS = [("latin", r"[A-Za-zÀ-ɏ]"), ("cyrillic", r"[Ѐ-ӿ]"), ("greek", r"[Ͱ-Ͽ]"), ("arabic", r"[؀-ۿ]"),
            ("hebrew", r"[֐-׿]"), ("devanagari", r"[ऀ-ॿ]"), ("thai", r"[฀-๿]"), ("khmer", r"[ក-៿]"),
            ("cjk", r"[぀-ヿ㐀-鿿가-힯]")]


def speech_problem(text: str, seconds: float, picker: str | None) -> str:
    """Why this transcript shouldn't be trusted, or "" if it looks like real talk."""
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    if not words:
        return "no speech"
    if picker == "visual":
        return "the clip was cut by movement and sound, not speech"
    if seconds > 0 and len(words) / seconds < 0.6:
        return "only a few scattered words"
    low = [w.lower() for w in words]
    if len(low) >= 6 and len(set(low)) / len(low) < 0.4:
        return "the same few words repeated"
    used = [name for name, rx in _SCRIPTS if len(re.findall(rx, text)) >= 2]
    if len(used) > 1:
        return "several alphabets mixed"
    return ""


# ---------- frames from the finished clip ----------

def frame_count(kind: str, seconds: float, draft_id: str) -> int:
    if kind == "Long-form":
        return int(min(10, max(5, seconds // 30)))
    return 6 if draft_id == "reel" else 4


def sample_frames(video: Path, seconds: float, n: int, cache: Path) -> list[bytes]:
    """n small JPEGs spread over the clip (longest side 512 px). Missing ffmpeg or file -> no frames."""
    out: list[bytes] = []
    if not video.is_file() or seconds <= 0:
        return out
    cache.mkdir(parents=True, exist_ok=True)
    for k in range(n):
        f = cache / f"{video.stem}_{n}_{k}.jpg"
        if not f.exists():
            t = seconds * (k + 0.5) / n
            try:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
                                "-frames:v", "1", "-vf",
                                "scale='if(gt(iw,ih),512,-2)':'if(gt(iw,ih),-2,512)'", "-q:v", "5", str(f)],
                               check=True, timeout=60, capture_output=True)
            except (OSError, subprocess.SubprocessError):
                continue
        if f.exists() and f.stat().st_size:
            out.append(f.read_bytes())
    return out


# ---------- with Claude ----------

def _voice(prefs: dict) -> str:
    bits = []
    if prefs.get("about"):
        bits.append(f"About the channel, in the creator's words: {prefs['about'].strip()[:600]}")
    if prefs.get("tone") in ("punchy", "friendly", "informative", "calm"):
        bits.append(f"Tone for titles and captions: {prefs['tone']}.")
    if prefs.get("emoji") is False:
        bits.append("Use no emoji at all.")
    if prefs.get("tags"):
        bits.append(f"Hashtags the creator always uses (they are added automatically, don't repeat them): {prefs['tags']}")
    return ("\n" + "\n".join(bits) + "\n") if bits else ""


def language_rule(prefs: dict, items: list[dict]) -> str:
    """One language for everything: the setting, else the language really spoken, else the speech setting/English."""
    lang = prefs.get("lang") or "video"
    if lang != "video":
        return f"in {LANGS.get(lang, lang)}, whatever language is spoken"
    fallback = LANGS.get(prefs.get("speech_lang") or "", "English")
    if any(not it["problem"] for it in items):
        return (f"in the language the creator really speaks in the videos (judge only from speech not marked "
                f"UNRELIABLE); if that is unclear, in {fallback}")
    return f"in {fallback} (none of the speech is reliable, so don't take the language from it)"


def _tracks() -> str:
    from .music import CATALOG, MOODS
    return "Background tracks (id: title, mood, how it sounds):\n" + "\n".join(
        f"  {t.id}: {t.title}, {MOODS[t.mood].lower()}, {t.feel}" for t in CATALOG)


def write_with_claude(items: list[dict], prefs: dict) -> dict[str, dict]:
    import anthropic

    content: list[dict] = [{"type": "text", "text": PROMPT.format(
        voice=_voice(prefs), language=language_rule(prefs, items), videos="(below)", tracks=_tracks())}]
    for it in items:
        speech = (f"UNRELIABLE ({it['problem']}), ignore: {it['text'][:400]}" if it["problem"] and it["text"]
                  else "none" if not it["text"] else it["text"])
        content.append({"type": "text", "text": f"\n[{it['id']}] {it['kind']}, {it['seconds']:.0f} s, from "
                                                f"{it['name'] or 'the footage'}. Working title (may be wrong): "
                                                f"{it['title']!r}\nSpeech: {speech}\nFrames:"})
        for jpg in it.get("frames") or []:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.standard_b64encode(jpg).decode()}})
        if not it.get("frames"):
            content.append({"type": "text", "text": "(no frames available)"})
    client = anthropic.Anthropic(max_retries=1)
    live: dict = {}

    def ask():
        with client.messages.stream(
            model=MODEL,
            max_tokens=16000,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": content}],
        ) as stream:
            live["stream"] = stream
            return stream.get_final_message()

    # Cancel stops waiting at once and closes the request (no need to wait for Claude to finish).
    msg = cancel.interruptible(ask, lambda: live["stream"].close() if "stream" in live else None)
    if msg.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined: {msg.stop_details}")
    if msg.stop_reason == "max_tokens":
        raise RuntimeError("Claude's answer was cut off")
    data = json.loads(next(b.text for b in msg.content if b.type == "text"))
    return {d["id"]: d for d in data["drafts"]}


# ---------- without Claude: from the transcript ----------

STOP = set("""
a about above after again all also am an and any are as at be because been before being below between both but by can
could did do does doing down during each few for from further get got had has have having he her here hers him his how i
if in into is it its itself just like me more most my no nor not now of off on once only or other our out over own really
right same she so some such than that the their them then there these they this those through to too under until up very
was we were what when where which while who why will with would you your yeah okay ok gonna want know think going thing
things something actually basically kind sort lot today video guys
aber alle allem allen aller alles als also am an ander andere anderen auch auf aus bei bin bis bist da damit dann das dass
dein deine dem den denn der des dich die dies diese diesem diesen dieser dieses dir doch dort du durch ein eine einem einen
einer eines einfach er es etwas euch euer für gegen gewesen hab habe haben hat hatte hätte hier hin hinter ich ihm ihn ihr
ihre im in ist ja jede jetzt kann kein keine können könnte machen man manche mehr mein meine mich mir mit muss musst nach
nicht nichts noch nun nur ob oder ohne schon sehr sein seine selbst sich sie sind so solche soll sollte sondern sonst über
um und uns unser unter viel vom von vor war waren warum was weg weil weiter welche wenn wer werde werden wie wieder will
wir wird wirklich wo wollen würde zu zum zur zwar zwischen eigentlich halt mal genau also okay irgendwie gerade gibt geht
heute leute video ganz immer dann sagen gesagt eben quasi bisschen
""".split())


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 2]


def _take(text: str, limit: int) -> str:
    """Whole sentences up to limit characters; cut at a word if even the first sentence is longer."""
    out = ""
    for s in _sentences(text):
        if len(out) + len(s) + 1 > limit:
            break
        out = (out + " " + s).strip()
    if not out and text:
        out = text[:limit].rsplit(" ", 1)[0].rstrip(",;:-") + "…"
    return out


def keywords(text: str, n: int = 4) -> list[str]:
    """Most repeated words. Words written with a capital mid-sentence (German nouns, names) count extra."""
    shown: dict[str, Counter] = {}
    counts: Counter = Counter()
    nouns: set[str] = set()
    for sentence in _sentences(text) or [text]:
        for i, w in enumerate(re.findall(r"[^\W\d_]{4,}", sentence, flags=re.UNICODE)):
            k = w.lower()
            if k in STOP:
                continue
            counts[k] += 1.5 if (i > 0 and w[0].isupper()) else 1
            shown.setdefault(k, Counter())[w] += 1
            if i > 0 and w[0].isupper():
                nouns.add(k)
    ranked = sorted(counts, key=lambda k: (-counts[k], -len(k)))
    if len(nouns) >= n:        # German: nouns are capitalised, and they make far better tags than adjectives
        ranked = [k for k in ranked if k in nouns]
    return [shown[k].most_common(1)[0][0] for k in ranked][:n]


def write_from_transcript(it: dict) -> dict:
    text = "" if it.get("problem") else it["text"]
    if not text:
        stem = Path(it["name"]).stem.replace("_", " ").replace("-", " ")
        return {"title": it["title"], "caption": "", "description": "", "hashtags": keywords(stem, 3)}
    first = _sentences(text)[0] if _sentences(text) else text
    title = it["title"]
    if it.get("picker") != "claude":           # the simple picker's title is just the clip's first words
        title = _take(first, 70) or title
    caption = _take(text, 200)
    description = _take(text, 300 if it["kind"] != "Long-form" else 900)
    return {"title": title, "caption": caption, "description": description, "hashtags": keywords(text, 4)}


# ---------- entry point ----------

def tag_list(tags) -> list[str]:
    """'#a #b, c' or ['a', '#b'] -> ['#a', '#b', '#c'] without duplicates."""
    if isinstance(tags, str):
        tags = re.split(r"[\s,]+", tags)
    out, seen = [], set()
    for t in tags or []:
        t = re.sub(r"[^\w]", "", str(t).lstrip("#"), flags=re.UNICODE)
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append("#" + t)
    return out


def add_copy(drafts: list[dict], job_dir: Path, prefs: dict | None = None, use_claude: bool = True) -> dict:
    """Fills title/caption/description/hashtags on each draft in place. Returns {"source", "note"}."""
    prefs = prefs or {}
    trans = transcripts(job_dir)
    items = [{"id": d["id"], "kind": d.get("kind", "Short"), "seconds": float(d.get("seconds") or 0),
              "title": d.get("title", ""), "name": d.get("source") or d.get("file", ""), "picker": d.get("picker"),
              "text": draft_text(d, trans)} for d in drafts]
    for it in items:
        it["problem"] = speech_problem(it["text"], it["seconds"], it["picker"])
    written, source, note = {}, "transcript", ""
    if use_claude and items:
        try:
            budget = 40                       # images per request; plenty for a day's drafts
            for d, it in zip(drafts, items):
                n = min(frame_count(it["kind"], it["seconds"], it["id"]), budget)
                it["frames"] = sample_frames(job_dir / d.get("file", ""), it["seconds"], n,
                                             job_dir / ".work" / "frames") if n > 0 else []
                budget -= len(it["frames"])
            written = write_with_claude(items, prefs)
            source = "claude"
        except Exception as e:  # no credentials, no network, refusal, ...
            note = f"{type(e).__name__}: {e}"[:300]
            print(f"Claude descriptions unavailable ({note}); writing them from the transcript.")
    always = tag_list(prefs.get("tags", ""))
    for d, it in zip(drafts, items):
        w = written.get(d["id"]) or write_from_transcript(it)
        d["title"] = (w.get("title") or d.get("title") or "").strip()[:LIMITS["youtube_title"]]
        d["caption"] = (w.get("caption") or "").strip()
        d["description"] = (w.get("description") or "").strip()
        d["hashtags"] = " ".join(tag_list(always + tag_list(w.get("hashtags") or []))[:8])
        d["copy_source"] = "claude" if d["id"] in written else "transcript"
        if w.get("mood"):
            d["mood"] = w["mood"]
        if w.get("music"):
            d["music_pick"] = str(w["music"]).strip()
            d["music_reason"] = str(w.get("music_reason") or "").strip()[:200]
    return {"source": source, "note": note}


# ---------- what each platform gets ----------

def _cut_bytes(s: str, n: int) -> str:
    b = s.encode("utf-8")
    return s if len(b) <= n else b[:n].decode("utf-8", "ignore")


def compose(platform: str, title: str, caption: str, description: str, hashtags: str, short: bool) -> dict:
    """The exact text sent to one platform: {"title", "text"}. Same rules as the preview in index.html."""
    tags = tag_list(hashtags)
    title = " ".join((title or "").replace("<", "").replace(">", "").split())[:LIMITS["youtube_title"]] or "Untitled"
    caption, description = (caption or "").strip(), (description or "").strip()
    if platform == "youtube":
        if short and "#shorts" not in {t.lower() for t in tags}:
            tags = ["#Shorts"] + tags
        body = (description or caption).replace("<", "").replace(">", "")
        tagline = " ".join(tags[:LIMITS["youtube_tags"]])
        text = (body + "\n\n" + tagline).strip() if tagline else body
        return {"title": title, "text": _cut_bytes(text, LIMITS["youtube_desc"])}
    key = {"instagram": "instagram", "facebook": "facebook", "tiktok": "tiktok"}[platform]
    body = caption or description or title
    if platform == "facebook" and not short and description:
        body = description                       # a long Page video has a title field, so the longer text fits
    tagline = " ".join(tags[:LIMITS[key + "_tags"]])
    room = LIMITS[key + "_caption"] - (len(tagline) + 2 if tagline else 0)
    body = body if len(body) <= room else body[:room - 1].rsplit(" ", 1)[0] + "…"
    return {"title": title, "text": (body + "\n\n" + tagline).strip() if tagline else body}
