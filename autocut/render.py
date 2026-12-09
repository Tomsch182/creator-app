"""ffmpeg rendering: vertical shorts with burned-in captions, and the trimmed long-form cut."""
from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

from .highlights import Clip
from .transcribe import Segment, Word, has_audio



# ---------- progress ----------
# While the pipeline wraps a render in `reporting(fn, seconds)`, every ffmpeg run reports how much of the expected
# output it has written (0..1) to fn, read from ffmpeg's own -progress output.
_report: tuple | None = None


class reporting:
    def __init__(self, fn, seconds: float):
        self.fn, self.seconds = fn, seconds

    def __enter__(self):
        global _report
        self.prev, _report = _report, (self.fn, self.seconds)
        return self

    def __exit__(self, *exc):
        global _report
        _report = self.prev


def _ff(cmd: list[str], **kw):
    """subprocess.run, plus progress reports for ffmpeg while `reporting` is active.
    Progress comes from ffmpeg's -progress lines on stdout (no temp file, so nothing for Windows to lock)."""
    if not _report or cmd[0] != "ffmpeg" or _report[1] <= 0:
        return subprocess.run(cmd, **kw)
    fn, total = _report
    cmd = cmd[:1] + ["-progress", "pipe:1", "-nostats"] + cmd[1:]
    check = kw.pop("check", False)
    kw.pop("capture_output", None)
    kw.pop("text", None)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace", **kw)
    err: list[str] = []
    reader = threading.Thread(target=lambda: err.append(proc.stderr.read()), daemon=True)
    reader.start()
    last = -1.0
    for line in proc.stdout:
        key, _, val = line.strip().partition("=")
        if key not in ("out_time_us", "out_time_ms"):  # both are microseconds
            continue
        try:
            f = min(max(int(val) / 1e6 / total, 0.0), 1.0)
        except ValueError:
            continue
        if f - last >= 0.01:
            last = f
            try:
                fn(f)
            except Exception:
                pass
    proc.wait()
    reader.join(5)
    stderr = "".join(err)
    if check and proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output="", stderr=stderr)
    return subprocess.CompletedProcess(cmd, proc.returncode, "", stderr)


def probe(video: Path) -> tuple[int, int, float]:
    """Display width, height (rotation applied, e.g. upright phone video) and duration."""
    out = _ff(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:stream_tags=rotate:stream_side_data=rotation:format=duration",
         "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    d = json.loads(out)
    s = d["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = s.get("tags", {}).get("rotate")
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rot = sd["rotation"]
    if rot is not None and abs(int(float(rot))) % 180 == 90:
        w, h = h, w
    return w, h, float(d["format"]["duration"])


SILENCE = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]   # stands in for a missing sound track
ENCODE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
          "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart"]


def frame_rate(video: Path) -> int:
    """Average frame rate rounded to a whole number (24..60), 30 if unknown."""
    out = _ff(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
         "-of", "csv=p=0", str(video)], capture_output=True, text=True,
    ).stdout.strip()
    try:
        num, den = out.split("/")
        fps = round(float(num) / float(den))
    except (ValueError, ZeroDivisionError):
        return 30
    return min(max(fps, 24), 60) if fps else 30


def face_center_x(video: Path, start: float, end: float, width: int) -> float:
    """Median horizontal face position across the clip (0..width). Falls back to the frame centre."""
    import cv2

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(str(video))
    xs = []
    t = start
    while t < end:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
        if len(faces):
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            xs.append(x + w / 2)
        t += 1.0
    cap.release()
    if not xs:
        return width / 2
    xs.sort()
    return xs[len(xs) // 2]


def _ass_time(t: float) -> str:
    t = max(t, 0)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def write_captions(words: list[Word], offset: float, path: Path, per_line: int = 3) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},78,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,1,0,0,0,100,100,0,0,1,6,2,2,60,60,520,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for i in range(0, len(words), per_line):
        chunk = words[i:i + per_line]
        text = " ".join(w.text for w in chunk).upper().replace("{", "(").replace("}", ")")
        lines.append(f"Dialogue: 0,{_ass_time(chunk[0].start - offset)},{_ass_time(chunk[-1].end - offset)},Default,,0,0,0,,{text}")
    font = "Arial" if os.name == "nt" else "DejaVu Sans"
    path.write_text(header.replace("{font}", font) + "\n".join(lines) + "\n", encoding="utf-8")


def words_in(segments: list[Segment], start: float, end: float) -> list[Word]:
    return [w for s in segments for w in s.words if w.start >= start - 0.05 and w.end <= end + 0.05]


def vertical_filter(video: Path, start: float, end: float, faces: bool = True) -> str:
    """Crop/scale to 1080x1920. Landscape or square footage gets a 9:16 window around the speaker's face
    (or the middle when there is none)."""
    width, height, _ = probe(video)
    if width / height > 9 / 16:
        crop_w = int(height * 9 / 16) // 2 * 2
        cx = face_center_x(video, start, end, width) if faces else width / 2
        x = int(min(max(cx - crop_w / 2, 0), width - crop_w))
        return f"crop={crop_w}:{height}:{x}:0,scale=1080:1920,setsar=1"
    return fit(1080, 1920)


def fit(w: int, h: int) -> str:
    """Fit the picture inside w x h. If its shape differs, fill the bars with a blurred, zoomed copy of itself
    instead of black (an upright phone clip inside a landscape edit, or the other way round)."""
    return (f"split[fg][bg];[bg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=30:2[bg2];"
            f"[fg]scale={w}:{h}:force_original_aspect_ratio=decrease[fg2];"
            f"[bg2][fg2]overlay=(W-w)/2:(H-h)/2,setsar=1")


def render_short(video: Path, clip: Clip, segments: list[Segment], out: Path, captions: bool = True) -> None:
    start, end = max(clip.start - 0.1, 0), clip.end + 0.3
    # Variable-rate phone footage can report 120 fps; output at the clip's average rate (24..60) instead.
    vf = vertical_filter(video, start, end) + f",fps={frame_rate(video)}"
    if captions and segments:
        ass = out.with_suffix(".ass")
        write_captions(words_in(segments, start, end), start, ass)
        # Filter arguments treat ':' as a separator, so a Windows path like C:/... breaks the ass filter.
        # Run ffmpeg from the clip's folder and give the subtitle file by bare name instead.
        vf += f",ass={ass.name}"
    sound = [] if has_audio(video) else SILENCE + ["-map", "0:v", "-map", "1:a", "-shortest"]
    _ff(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(Path(video).resolve())]
        + sound + ["-vf", vf] + ENCODE + [out.name],
        check=True, cwd=out.resolve().parent, capture_output=True, text=True,
    )


def render_piece(video: Path, start: float, end: float, out: Path, size: tuple[int, int],
                 captions_ass: Path | None = None, fps: int = 30) -> None:
    """One piece of a multi-clip edit, normalised (size, frame rate, sound format) so pieces can be joined."""
    w, h = size
    if h > w:
        vf = vertical_filter(video, start, end)
    else:
        vf = fit(w, h)
    vf += f",fps={fps}"
    if captions_ass is not None:
        vf += f",ass={captions_ass.name}"
    sound = [] if has_audio(video) else SILENCE + ["-map", "0:v", "-map", "1:a", "-shortest"]
    _ff(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(Path(video).resolve())]
        + sound + ["-vf", vf, "-af", "aresample=48000"] + ENCODE + [out.name],
        check=True, cwd=out.resolve().parent, capture_output=True, text=True,
    )


def join(pieces: list[Path], out: Path, workdir: Path) -> None:
    """Join normalised pieces end to end (re-encoded, so the joins stay in sync)."""
    if len(pieces) == 1:
        os.replace(pieces[0], out)
        return
    graph = "".join(f"[{i}:v][{i}:a]" for i in range(len(pieces))) + f"concat=n={len(pieces)}:v=1:a=1[v][a]"
    head = ["ffmpeg", "-y", "-loglevel", "error"]
    for p in pieces:
        head += ["-i", str(p.resolve())]
    _run_graph(head, graph, ["-map", "[v]", "-map", "[a]"] + ENCODE + [str(out.resolve())], workdir / "join_filter.txt")


def add_music(video: Path, music: Path, out: Path) -> None:
    """Replace the sound with a music track (looped if short), fading in and out."""
    _, _, dur = probe(video)
    fade = min(1.5, dur / 4)
    _ff(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video.resolve()), "-stream_loop", "-1", "-i", str(music.resolve()),
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-t", f"{dur:.3f}",
         "-af", f"afade=t=in:d=0.3,afade=t=out:st={max(dur - fade, 0):.3f}:d={fade:.3f}",
         "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(out.resolve())],
        check=True, capture_output=True, text=True,
    )


def _run_graph(head: list[str], graph: str, rest: list[str], script: Path) -> None:
    script.write_text(graph, encoding="utf-8")
    # ffmpeg 8 removed -filter_complex_script in favour of "-/filter_complex <file>" (added in 7.1).
    try:
        _ff(head + ["-/filter_complex", str(script.resolve())] + rest,
                       check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        err = (e.stderr or "").lower()
        if "unrecognized option" not in err and "option not found" not in err:
            raise
        _ff(head + ["-filter_complex_script", str(script.resolve())] + rest,
                       check=True, capture_output=True, text=True)


def keep_intervals(segments: list[Segment], drop_ids: set[int], duration: float,
                   pad_before: float = 0.15, pad_after: float = 0.3, max_gap: float = 0.5) -> list[tuple[float, float]]:
    """Speech we keep, padded, with silences longer than max_gap removed."""
    spans = []
    for s in segments:
        if s.id in drop_ids:
            continue
        # Split inside a segment too, wherever there's a long pause between words.
        words = s.words or [Word(s.start, s.end, s.text)]
        a = words[0].start
        for prev, w in zip(words, words[1:]):
            if w.start - prev.end > max_gap:
                spans.append((a, prev.end))
                a = w.start
        spans.append((a, words[-1].end))
    merged: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        a, b = max(a - pad_before, 0), min(b + pad_after, duration)
        if b <= a:  # speech past the end of the file
            continue
        if merged and a - merged[-1][1] <= max_gap:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def render_longform(video: Path, intervals: list[tuple[float, float]], out: Path, workdir: Path,
                    size: tuple[int, int] | None = None) -> None:
    """Keep only `intervals` of the video. With size, also scale/pad to that frame and a fixed 30 fps, so several
    of these can be joined into one compilation."""
    expr = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in intervals)
    fps = 30 if size else frame_rate(video)
    post = ""
    if size:
        w, h = size
        post = "," + fit(w, h).replace("[bg]", "[lbg]").replace("[fg]", "[lfg]").replace("[bg2]", "[lbg2]").replace("[fg2]", "[lfg2]")
    head = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(Path(video).resolve())]
    if has_audio(video):
        audio = f"[0:a]aselect='{expr}',asetpts=N/SR/TB,aresample=48000[a]"
    else:
        kept = sum(b - a for a, b in intervals)
        head += ["-f", "lavfi", "-t", f"{kept:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        audio = "[1:a]anull[a]"
    graph = (
        # Phone footage is often variable frame rate; resample to a constant rate first, otherwise
        # N/FRAME_RATE timestamps run fast and then freeze against the audio.
        f"[0:v]fps={fps},select='{expr}',setpts=N/{fps}/TB{post}[v];" + audio
    )
    rest = ["-map", "[v]", "-map", "[a]"] + ENCODE + [str(out.resolve())]
    _run_graph(head, graph, rest, workdir / f"{out.stem}_filter.txt")
