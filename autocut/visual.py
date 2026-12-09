"""Finding moments in footage without talking: motion, scene changes and loudness.

Used for videos where the transcript is (nearly) empty: action clips, B-roll, pets, travel, sport.
Everything here is a heuristic. It favours stretches where the picture moves and the sound is lively, and starts
and ends clips on scene changes when one is close. It cannot tell a goal from a camera shake.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS = 4          # analysis samples per second
SIZE = 64        # frames are shrunk to SIZE x SIZE grey for analysis


@dataclass
class Activity:
    """Per-sample (1/FPS s) scores for one video, each 0..1."""
    motion: np.ndarray
    loud: np.ndarray
    dark: np.ndarray        # 1 where the picture is nearly black (lens covered, pocket)
    cuts: list[float]       # scene-change times in seconds
    duration: float

    @property
    def score(self) -> np.ndarray:
        s = 0.6 * self.motion + 0.4 * self.loud
        return s * (1 - 0.9 * self.dark)


def _rank(x: np.ndarray) -> np.ndarray:
    """Spread values evenly over 0..1 by rank, so one loud bang or whip-pan doesn't squash everything else."""
    if len(x) < 2 or np.ptp(x) == 0:
        return np.zeros_like(x, dtype=float)
    xs = np.sort(x)
    # Ties share their average rank (a static shot is all zeros and must not get spread-out scores).
    r = (np.searchsorted(xs, x, "left") + np.searchsorted(xs, x, "right") - 1) / 2
    return r / (len(x) - 1)


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) < n or n < 2:
        return x
    return np.convolve(x, np.ones(n) / n, mode="same")


def grey_frames(video: Path) -> np.ndarray:
    """Tiny grey frames at FPS. ffmpeg applies phone rotation and handles variable frame rate itself."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-an", "-vf", f"fps={FPS},scale={SIZE}:{SIZE}",
         "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        check=True, capture_output=True,
    ).stdout
    n = len(raw) // (SIZE * SIZE)
    return np.frombuffer(raw[: n * SIZE * SIZE], dtype=np.uint8).reshape(n, SIZE, SIZE).astype(np.float32)


def analyse(video: Path, samples: np.ndarray | None, duration: float) -> Activity:
    """samples: the 16 kHz mono audio (None if the video has no sound)."""
    frames = grey_frames(video)
    n = len(frames)
    if n < 2:
        z = np.zeros(max(n, 1))
        return Activity(z, z, z, [], duration)
    diff = np.zeros(n)
    diff[1:] = np.abs(frames[1:] - frames[:-1]).mean(axis=(1, 2))
    diff[0] = diff[1]
    brightness = frames.mean(axis=(1, 2))

    # Scene changes: a jump far above the usual frame-to-frame change.
    med = float(np.median(diff)) + 1e-3
    cuts = [i / FPS for i in range(1, n) if diff[i] > max(6 * med, 18) and diff[i] >= diff[max(i - 1, 0)]]
    # A cut is one spike; don't let it count as a burst of motion.
    motion = diff.copy()
    for t in cuts:
        motion[int(t * FPS)] = med

    if samples is not None and len(samples):
        hop = 16000 // FPS
        m = min(n, len(samples) // hop)
        rms = np.sqrt((samples[: m * hop].reshape(m, hop) ** 2).mean(axis=1) + 1e-12)
        loud = np.zeros(n)
        loud[:m] = 20 * np.log10(rms)
        loud[m:] = loud[:m].min() if m else 0
    else:
        loud = np.zeros(n)

    return Activity(
        motion=_smooth(_rank(_smooth(motion, FPS)), FPS),
        loud=_smooth(_rank(loud), FPS) if loud.any() else loud,
        dark=(brightness < 18).astype(float),
        cuts=cuts,
        duration=duration,
    )


def _snap(t: float, cuts: list[float], within: float) -> float:
    near = [c for c in cuts if abs(c - t) <= within]
    return min(near, key=lambda c: abs(c - t)) if near else t


def best_windows(act: Activity, length: float, n: int, min_len: float | None = None) -> list[tuple[float, float, float]]:
    """Up to n non-overlapping windows of about `length` seconds with the most activity: (start, end, score).
    Ends are moved to a nearby scene change so clips don't start or stop mid-shot."""
    score = act.score
    dur = act.duration
    length = min(length, dur)
    if min_len is not None and length < min_len * 0.7:
        return []
    w = max(int(length * FPS), 1)
    if len(score) <= w:
        return [(0.0, dur, float(score.mean()) if len(score) else 0.0)]
    sums = np.convolve(score, np.ones(w), mode="valid") / w
    picked: list[tuple[float, float, float]] = []
    for i in np.argsort(-sums):
        a, b = i / FPS, i / FPS + length
        if any(not (b <= pa or a >= pb) for pa, pb, _ in picked):
            continue
        a = max(_snap(a, act.cuts, 1.5), 0.0)
        b = min(_snap(b, act.cuts, 1.5), dur)
        if b - a < length * 0.6:
            continue
        if any(not (b <= pa or a >= pb) for pa, pb, _ in picked):
            continue
        picked.append((round(float(a), 2), round(float(b), 2), float(sums[i])))
        if len(picked) == n:
            break
    return picked


def keep_active(act: Activity, min_keep: float = 0.35, max_dead: float = 3.0) -> list[tuple[float, float]]:
    """Long-form for footage without talking: drop dark stretches and long dead spells (static picture, quiet),
    keep the rest. Dead spells shorter than max_dead seconds stay in, so the edit doesn't stutter.
    Keeps at least min_keep of the video even when everything looks calm."""
    score = act.score
    n = len(score)
    if n == 0:
        return [(0.0, act.duration)]
    thresh = min(float(np.quantile(score, 0.25)), 0.25)
    alive = (score > thresh) & (act.dark < 1)
    # Fill short dead gaps.
    gap = int(max_dead * FPS)
    i = 0
    while i < n:
        if not alive[i]:
            j = i
            while j < n and not alive[j]:
                j += 1
            if j - i < gap and i > 0 and j < n:
                alive[i:j] = True
            i = j
        else:
            i += 1
    if alive.mean() < min_keep:  # nearly everything calm: fall back to the liveliest part
        alive = score >= np.quantile(score, 1 - min_keep)
    spans, start = [], None
    for k in range(n + 1):
        on = k < n and alive[k]
        if on and start is None:
            start = k
        elif not on and start is not None:
            a, b = start / FPS, min(k / FPS, act.duration)
            if b - a >= 1.0:
                spans.append((round(float(a), 2), round(float(b), 2)))
            start = None
    return spans or [(0.0, act.duration)]
