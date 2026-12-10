"""The same moment in two uploads: a phone's own highlight video next to the clips it was made from, a clip saved
twice, a screen recording of a video. Without a check the reel and the long-form show it twice and two shorts are cut
from one moment.

Every video gets a tiny fingerprint, 8 per second: a 16 x 16 grey frame, contrast-normalised. Two stretches count as
the same footage when at least RUN samples in a row match at a steady time offset; a steady offset is what tells a
copy from a static camera watching the same corner at another time (the riders differ, so the run breaks).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RATE = 8          # fingerprint samples per second (matching steps through the first video at STEP of these)
STEP = 4          # -> 2 samples per second from the first video, each compared with the nearest of 8 per second in
                  #    the other: a rider crossing close to the lens changes a lot in 1/4 s, so the sample times must
                  #    nearly line up for a copy to be recognised
SIDE = 16
THRESH = 0.35     # GUESS: mean absolute difference of normalised frames; a re-encoded copy is ~0.1, other shots >0.6
RUN = 4           # steps in a row (2 s): two recordings from one tripod spot can look alike for a moment
LOOSE = 0.6       # GUESS: inside a found copy, frames this close to the expected ones still count (fast action)
BRIDGE = 2.5      # seconds of such looser frames in a row


def fingerprints(video: Path, cache: Path | None = None) -> np.ndarray:
    """(n, 256) float32, one row per 1/RATE s. Empty when the video can't be read."""
    if cache and cache.exists():
        try:
            return np.load(cache)
        except Exception:
            pass
    from .render import analysis_frames
    try:
        raw = analysis_frames(video, [], f"fps={RATE},scale={SIDE}:{SIDE}:flags=area", "gray")
    except Exception:
        return np.zeros((0, SIDE * SIDE), np.float32)
    n = len(raw) // (SIDE * SIDE)
    x = np.frombuffer(raw[: n * SIDE * SIDE], np.uint8).reshape(n, SIDE * SIDE).astype(np.float32)
    x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 8.0)
    if cache:
        try:
            np.save(cache, x)
        except Exception:
            pass
    return x


def matches(a: np.ndarray, b: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Stretches of a that also appear in b: (a_start, a_end, b_start, b_end) in seconds."""
    if not len(a) or not len(b):
        return []
    a = a[::STEP]
    best, dist = _nearest(a, b)
    ok = dist < THRESH
    out = []
    i = 0
    while i < len(a):
        if not ok[i]:
            i += 1
            continue
        j = i
        off = best[i] - i * STEP
        last_ok = i
        while j + 1 < len(a):
            k = j + 1
            if ok[k] and abs((best[k] - k * STEP) - off) <= STEP // 2 + 1:
                j = last_ok = k
                continue
            # Once the copy's offset is known, a fast close pass may differ more between samples than THRESH allows:
            # compare with the frames where the copy should be, more loosely, for up to BRIDGE seconds.
            e = k * STEP + off
            lo, hi = max(0, e - STEP // 2), min(len(b), e + STEP // 2 + 1)
            if lo < hi and k - last_ok <= BRIDGE * RATE / STEP and \
                    float(np.abs(b[lo:hi] - a[k]).mean(axis=1).min()) < LOOSE:
                j = k
                continue
            break
        j = last_ok if j - last_ok > 0 and not _near_end(j, len(a)) else j
        # A copy changes over the run; a static shot of an empty place matches any other recording from the same
        # spot, so a run whose frames hardly change isn't evidence of a copy.
        moving = np.abs(a[i:j + 1] - a[i]).mean(axis=1).max() > 0.08   # GUESS
        if j - i + 1 >= RUN and moving:
            out.append((i * STEP / RATE, (j + 1) * STEP / RATE, best[i] / RATE, (j * STEP + off + STEP) / RATE))
        i = j + 1
    return out


def _near_end(j: int, n: int) -> bool:
    return j >= n - 1


def _nearest(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row of a: index of the closest row of b and its distance (in chunks, to bound memory)."""
    idx = np.zeros(len(a), dtype=int)
    dist = np.zeros(len(a), dtype=np.float32)
    step = max(1, 4_000_000 // max(len(b) * a.shape[1], 1))
    for s in range(0, len(a), step):
        d = np.abs(a[s:s + step, None, :] - b[None, :, :]).mean(axis=2)
        idx[s:s + step] = d.argmin(axis=1)
        dist[s:s + step] = d.min(axis=1)
    return idx, dist


def min_distance(a: np.ndarray, b: np.ndarray) -> float:
    """For reporting: how close the closest pair of samples is (helps tune THRESH)."""
    if not len(a) or not len(b):
        return float("nan")
    return float(_nearest(a, b)[1].min())


def shared(spans_x: list[tuple[float, float]], spans_y: list[tuple[float, float]],
           m: list[tuple[float, float, float, float]]) -> float:
    """Seconds of spans_x (video X) that show the same footage as spans_y (video Y), given matches(X, Y)."""
    got = 0.0
    for xa, xb, ya, _ in m:
        off = ya - xa
        for a, b in spans_x:
            lo, hi = max(a, xa), min(b, xb)
            if hi <= lo:
                continue
            got += overlap([(lo + off, hi + off)], spans_y)
    return got


def overlap(spans: list[tuple[float, float]], stretches: list[tuple[float, float]]) -> float:
    """Seconds of spans that fall inside stretches."""
    got = 0.0
    for a, b in spans:
        for x, y in stretches:
            got += max(0.0, min(b, y) - max(a, x))
    return got


def subtract(spans: list[tuple[float, float]], cut: list[tuple[float, float]],
             min_piece: float = 1.0) -> list[tuple[float, float]]:
    out = list(spans)
    for x, y in cut:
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
    return [(a, b) for a, b in out if b - a >= min_piece]
