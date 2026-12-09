"""Pick short-clip moments and bad takes from the transcript.

Uses Claude when credentials are available (ANTHROPIC_API_KEY or `ant auth login`);
otherwise falls back to a crude heuristic so the pipeline still runs end to end.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .transcribe import Segment

MODEL = "claude-opus-5-5"


@dataclass
class Clip:
    start: float
    end: float
    title: str
    hook: str
    reason: str


@dataclass
class Plan:
    shorts: list[Clip]
    drop_segment_ids: list[int]  # retakes, false starts, off-topic chatter for the long-form cut
    longform_title: str
    source: str  # "claude" or "heuristic"
    note: str = ""  # why the heuristic was used, if it was


SCHEMA = {
    "type": "object",
    "properties": {
        "shorts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_segment": {"type": "integer"},
                    "end_segment": {"type": "integer"},
                    "title": {"type": "string"},
                    "hook": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["start_segment", "end_segment", "title", "hook", "reason"],
                "additionalProperties": False,
            },
        },
        "drop_segment_ids": {"type": "array", "items": {"type": "integer"}},
        "longform_title": {"type": "string"},
    },
    "required": ["shorts", "drop_segment_ids", "longform_title"],
    "additionalProperties": False,
}

PROMPT = """You are editing a creator's raw, self-recorded footage. Below is the transcript, one numbered segment per line with timestamps in seconds.

Do two things:
1. Pick up to {n} standalone moments for vertical short-form clips (TikTok, Reels, Shorts). Each must be {min_s}-{max_s} seconds long, make sense without the rest of the video, and open with a strong hook in the first sentence. Give the first and last segment number (inclusive). Prefer moments with a clear payoff: a surprising claim, a story with a punchline, a concrete tip. Don't overlap clips.
2. For the long-form cut, list segment numbers to remove: false starts, repeated retakes (keep only the last good take), "let me start over", mic checks, and off-topic chatter. Don't remove content just because it is slow.

Also give a working title for the long-form video.

Transcript:
{transcript}"""


def _fmt(segments: list[Segment]) -> str:
    return "\n".join(f"[{s.id}] {s.start:.1f}-{s.end:.1f}: {s.text}" for s in segments)


def _clamp(segments: list[Segment], a: int, b: int, min_s: float, max_s: float) -> tuple[float, float] | None:
    ids = {s.id: s for s in segments}
    if a not in ids or b not in ids or b < a:
        return None
    start, end = ids[a].start, ids[b].end
    # Trim from the end, on segment boundaries, if the model overshot.
    while end - start > max_s and b > a:
        b -= 1
        end = ids[b].end
    if end - start < min_s * 0.7:
        return None
    return start, end


def plan_with_claude(segments: list[Segment], n: int, min_s: float, max_s: float) -> Plan:
    import anthropic

    client = anthropic.Anthropic(max_retries=1)
    with client.messages.stream(
        model=MODEL,
        max_tokens=32000,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": PROMPT.format(n=n, min_s=int(min_s), max_s=int(max_s), transcript=_fmt(segments))}],
    ) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined: {msg.stop_details}")
    data = json.loads(next(b.text for b in msg.content if b.type == "text"))
    shorts = []
    for c in data["shorts"]:
        span = _clamp(segments, c["start_segment"], c["end_segment"], min_s, max_s)
        if span:
            shorts.append(Clip(span[0], span[1], c["title"], c["hook"], c["reason"]))
    return Plan(shorts, data["drop_segment_ids"], data["longform_title"], "claude")


def plan_heuristic(segments: list[Segment], n: int, min_s: float, max_s: float) -> Plan:
    """Fallback: densest-speech windows, no retake detection. Only proves the plumbing."""
    target = (min_s + max_s) / 2
    candidates = []
    for i in range(len(segments)):
        j, words = i, 0
        while j < len(segments) and segments[j].end - segments[i].start < target:
            words += len(segments[j].words)
            j += 1
        if j == i or segments[j - 1].end - segments[i].start < min_s:
            continue
        dur = segments[j - 1].end - segments[i].start
        candidates.append((words / dur, segments[i].start, segments[j - 1].end, segments[i].text))
    candidates.sort(reverse=True)
    picked: list[Clip] = []
    for rate, a, b, text in candidates:
        if all(b <= c.start or a >= c.end for c in picked):
            picked.append(Clip(a, b, text[:60], text, f"heuristic: {rate:.1f} words/s"))
        if len(picked) == n:
            break
    return Plan(sorted(picked, key=lambda c: c.start), [], "Untitled", "heuristic")


def make_plan(segments: list[Segment], n: int = 3, min_s: float = 20, max_s: float = 60) -> Plan:
    # Credentials can come from ANTHROPIC_API_KEY or an `ant auth login` profile, so just try.
    try:
        return plan_with_claude(segments, n, min_s, max_s)
    except Exception as e:  # no credentials, no network, refusal, ...
        note = f"{type(e).__name__}: {e}"[:300]
        print(f"Claude highlight picking unavailable ({note}); using heuristic clip picker.")
        plan = plan_heuristic(segments, n, min_s, max_s)
        plan.note = note
        return plan
