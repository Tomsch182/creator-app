"""ffmpeg rendering.

Everything is cut with one function, render_edit(): a list of spans of the source played back to back (jump cuts),
each reframed to the output size, with short audio fades at every cut so joins don't click, loudness levelled for
phones (-14 LUFS), optional word-by-word captions, an on-screen hook and photo cutaways.

Reframing follows the speaker's face smoothly (detected a few times per second, then smoothed like a camera operator
would: it holds still until the face drifts off, then eases over). Shorts alternate between a normal and a slightly
punched-in framing at jump cuts, which hides the cut and keeps the picture moving.

Speed: an NVIDIA graphics card encodes the video (NVENC) when ffmpeg and the card support it; otherwise x264.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .transcribe import Segment, Word, has_audio, is_filler


# ---------- progress ----------
# While the pipeline wraps a render in `reporting(fn, seconds)`, every ffmpeg run reports how much of the expected
# output it has written (0..1) to fn, read from ffmpeg's own -progress output. Per thread, so shorts can be cut in
# parallel with each reporting its own progress.
_local = threading.local()


class reporting:
    def __init__(self, fn, seconds: float):
        self.fn, self.seconds = fn, seconds

    def __enter__(self):
        self.prev = getattr(_local, "report", None)
        _local.report = (self.fn, self.seconds)
        return self

    def __exit__(self, *exc):
        _local.report = self.prev


def _ff(cmd: list[str], **kw):
    """subprocess.run, plus progress reports for ffmpeg while `reporting` is active.
    Progress comes from ffmpeg's -progress lines on stdout (no temp file, so nothing for Windows to lock)."""
    report = getattr(_local, "report", None)
    if not report or cmd[0] != "ffmpeg" or report[1] <= 0:
        return subprocess.run(cmd, **kw)
    fn, total = report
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


# ---------- probing ----------

_PROBE: dict = {}


def probe(video: Path) -> tuple[int, int, float]:
    """Display width, height (rotation applied, e.g. upright phone video) and duration."""
    key = str(video)
    if key in _PROBE:
        return _PROBE[key]
    out = subprocess.run(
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
    _PROBE[key] = (w, h, float(d["format"]["duration"]))
    return _PROBE[key]


def frame_rate(video: Path) -> int:
    """Average frame rate rounded to a whole number (24..60), 30 if unknown."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
         "-of", "csv=p=0", str(video)], capture_output=True, text=True,
    ).stdout.strip()
    try:
        num, den = out.split("/")
        fps = round(float(num) / float(den))
    except (ValueError, ZeroDivisionError):
        return 30
    return min(max(fps, 24), 60) if fps else 30


# ---------- encoder: graphics card when possible ----------

_ENC: dict = {}
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
NVENC = ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "21", "-b:v", "0"]
AUDIO_OUT = ["-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]


def gpu_encoder() -> bool:
    """Can ffmpeg encode on an NVIDIA card here? Checked once with a tiny test encode."""
    if "nvenc" not in _ENC:
        ok = False
        if not os.environ.get("CREATOR_APP_NO_GPU"):
            try:
                r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.2",
                                    "-pix_fmt", "yuv420p"] + NVENC + ["-f", "null", "-"],
                                   capture_output=True, text=True, timeout=30)
                ok = r.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                ok = False
        _ENC["nvenc"] = ok
    return _ENC["nvenc"]


def encode_args(gpu: bool | None = None) -> list[str]:
    gpu = gpu_encoder() if gpu is None else gpu
    return (NVENC if gpu else X264) + ["-pix_fmt", "yuv420p"] + AUDIO_OUT + ["-movflags", "+faststart"]


def encoder_label() -> str:
    return "graphics card" if gpu_encoder() else "processor"


def _run_encode(head: list[str], graph: str, maps: list[str], out: Path, script: Path, cwd: Path | None = None):
    """Run one filter-graph render; if the graphics card encoder fails mid-way, redo it on the processor."""
    for gpu in ([True, False] if gpu_encoder() else [False]):
        h = head if gpu else _no_hwaccel(head)
        try:
            return _run_graph(h, graph, maps + encode_args(gpu) + [str(out.resolve())], script, cwd)
        except subprocess.CalledProcessError as e:
            if not gpu:
                raise
            print(f"Graphics card encoding failed ({(e.stderr or '')[-200:]}); using the processor.")


HWDEC = ["-hwaccel", "cuda"]


def analysis_frames(video: Path, seek: list[str], vf: str, pix_fmt: str) -> bytes:
    """Small raw frames for analysis (faces, motion). Decoded on the NVIDIA card when there is one: 4K phone HEVC
    is the slow part here, not the analysis."""
    tail = seek + ["-i", str(video), "-an", "-vf", vf, "-pix_fmt", pix_fmt, "-f", "rawvideo", "-"]
    if gpu_encoder():
        r = subprocess.run(["ffmpeg", "-v", "error"] + HWDEC + tail, capture_output=True)
        if r.returncode == 0 and r.stdout:
            return r.stdout
    return subprocess.run(["ffmpeg", "-v", "error"] + tail, capture_output=True).stdout


def concat_copy(pieces: list[Path], out: Path, workdir: Path) -> bool:
    """Join pieces without re-encoding when they all share the same format (size, frame rate, codec settings).
    Returns False (and leaves no output) when they don't, so the caller re-encodes."""
    def sig(p: Path):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_name,profile,width,height,r_frame_rate,pix_fmt,sample_rate,channels",
                            "-of", "json", str(p)], capture_output=True, text=True)
        try:
            return json.dumps(sorted(json.loads(r.stdout)["streams"], key=lambda x: x.get("codec_name", "")),
                              sort_keys=True)
        except (ValueError, KeyError):
            return None
    sigs = {sig(p) for p in pieces}
    if len(sigs) != 1 or None in sigs:
        return False
    lst = workdir / f"{out.stem}_list.txt"
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in pieces), encoding="utf-8")
    r = _ff(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst.resolve()),
             "-c", "copy", "-movflags", "+faststart", str(out.resolve())], capture_output=True, text=True)
    if r.returncode:
        try:
            out.unlink()
        except OSError:
            pass
        return False
    return True


def _no_hwaccel(head: list[str]) -> list[str]:
    out, i = [], 0
    while i < len(head):
        if head[i] == "-hwaccel":
            i += 2
            continue
        out.append(head[i])
        i += 1
    return out


def _run_graph(head: list[str], graph: str, rest: list[str], script: Path, cwd: Path | None = None):
    script.write_text(graph, encoding="utf-8")
    # ffmpeg 8 removed -filter_complex_script in favour of "-/filter_complex <file>" (added in 7.1).
    try:
        return _ff(head + ["-/filter_complex", str(script.resolve())] + rest,
                   check=True, capture_output=True, text=True, cwd=cwd)
    except subprocess.CalledProcessError as e:
        err = (e.stderr or "").lower()
        if "unrecognized option" not in err and "option not found" not in err:
            raise
        return _ff(head + ["-filter_complex_script", str(script.resolve())] + rest,
                   check=True, capture_output=True, text=True, cwd=cwd)


# ---------- face tracking ----------

@dataclass
class Track:
    """Smoothed face position over source time: t (s), x and y (0..1 of the frame), face height (0..1)."""
    t: list[float] = field(default_factory=list)
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    size: float = 0.0
    found: bool = False

    def at(self, t: float) -> tuple[float, float]:
        if not self.found:
            return 0.5, 0.42
        import bisect
        i = bisect.bisect_left(self.t, t)
        if i <= 0:
            return self.x[0], self.y[0]
        if i >= len(self.t):
            return self.x[-1], self.y[-1]
        t0, t1 = self.t[i - 1], self.t[i]
        f = (t - t0) / (t1 - t0) if t1 > t0 else 0
        return self.x[i - 1] + (self.x[i] - self.x[i - 1]) * f, self.y[i - 1] + (self.y[i] - self.y[i - 1]) * f


_DETECT: dict = {}
YUNET = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"   # OpenCV Zoo, MIT licence


def _detector(w: int, h: int):
    """YuNet (a small neural face detector shipped with the app; handles turned heads, close-ups and poor light far
    better than the old Haar cascades), or the Haar cascades if it can't load. One per thread: not thread-safe."""
    import cv2

    key = (threading.get_ident(), w, h)
    if key not in _DETECT:
        det = None
        try:
            det = ("yunet", cv2.FaceDetectorYN.create(str(YUNET), "", (w, h), 0.6, 0.3, 50))
        except Exception:
            d = cv2.data.haarcascades
            det = ("haar", cv2.CascadeClassifier(d + "haarcascade_frontalface_default.xml"))
        _DETECT[key] = det
    return _DETECT[key]


def _faces(det, frame_bgr) -> list[tuple[float, float, float, float]]:
    import cv2

    kind, d = det
    if kind == "yunet":
        _, f = d.detect(frame_bgr)
        return [] if f is None else [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in f]
    g = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
    m = max(24, int(min(g.shape) * 0.08))
    return [tuple(map(float, r)) for r in d.detectMultiScale(g, 1.15, 5, minSize=(m, m))]


def face_track(video: Path, start: float, end: float, per_second: float = 4.0) -> Track:
    """Detect the main face a few times a second between start and end and smooth the path."""
    import numpy as np

    W, H, _ = probe(video)
    aw = 320 if W <= H else 480
    ah = int(round(aw * H / W / 2) * 2)
    start = max(start, 0.0)
    raw = analysis_frames(video, ["-ss", f"{start:.3f}", "-to", f"{end:.3f}"],
                          f"fps={per_second},scale={aw}:{ah}", "bgr24")
    fsize = aw * ah * 3
    n = len(raw) // fsize
    if n == 0:
        return Track()
    frames = np.frombuffer(raw[: n * fsize], dtype=np.uint8).reshape(n, ah, aw, 3)
    det = _detector(aw, ah)
    pts: list[tuple[float, float, float, float] | None] = []
    prev = None
    for k in range(n):
        faces = _faces(det, frames[k])
        if faces:
            # The biggest face, but stick with the one we were following if it's still about as big.
            def key(f):
                x, y, w, h = f
                d = 0 if prev is None else abs((x + w / 2) / aw - prev[0])
                return w * h * (1.4 if d < 0.1 else 1.0)
            x, y, w, h = max(faces, key=key)
            prev = ((x + w / 2) / aw, (y + h / 2) / ah, h / ah)
            pts.append((start + k / per_second, *prev))
        else:
            pts.append(None)
    hits = [p for p in pts if p]
    if len(hits) < max(2, 0.15 * n):
        return Track()
    ts = [start + k / per_second for k in range(n)]
    xs = np.interp(ts, [p[0] for p in hits], [p[1] for p in hits])
    ys = np.interp(ts, [p[0] for p in hits], [p[2] for p in hits])
    xs, ys = _camera(xs, per_second, 0.06), _camera(ys, per_second, 0.05)
    return Track(ts, list(map(float, xs)), list(map(float, ys)), float(np.median([p[3] for p in hits])), True)


def _camera(v, rate: float, dead: float):
    """A calm virtual camera: median filter out detector jitter, hold still while the face stays within a dead
    zone, then ease towards it (smoothed both ways so it starts moving a little before the face does)."""
    import numpy as np

    v = np.asarray(v, dtype=float)
    k = max(3, int(rate * 1.2) | 1)
    pad = np.pad(v, k // 2, mode="edge")
    med = np.array([np.median(pad[i:i + k]) for i in range(len(v))])
    cam = np.empty_like(med)
    cur = med[0]
    for i, target in enumerate(med):
        if abs(target - cur) > dead:
            cur = target - np.sign(target - cur) * dead * 0.5
        cam[i] = cur
    a = min(1.0, 1.6 / rate)   # about 0.6 s of easing
    for _ in range(2):
        for i in range(1, len(cam)):
            cam[i] = cam[i - 1] + a * (cam[i] - cam[i - 1])
        cam = cam[::-1]
    return cam


def _piecewise(times: list[float], vals: list[float], tol: float) -> str:
    """ffmpeg expression in t for a path through (time, value) points, simplified to a few linear pieces."""
    pts = _simplify(list(zip(times, vals)), tol)
    if len(pts) == 1 or all(abs(p[1] - pts[0][1]) < tol for p in pts):
        return f"{pts[0][1]:.1f}"
    terms = []
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        slope = (v1 - v0) / (t1 - t0) if t1 > t0 else 0
        lo = "" if t0 <= 0 else f"gte(t,{t0:.3f})*"
        terms.append(f"{lo}lt(t,{t1:.3f})*({v0:.1f}+{slope:.3f}*(t-{t0:.3f}))")
    terms.append(f"gte(t,{pts[-1][0]:.3f})*{pts[-1][1]:.1f}")
    return "+".join(terms)


def _simplify(pts: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker on a time series."""
    if len(pts) < 3:
        return pts
    (t0, v0), (t1, v1) = pts[0], pts[-1]
    best, idx = 0.0, 0
    for i in range(1, len(pts) - 1):
        t, v = pts[i]
        expect = v0 + (v1 - v0) * (t - t0) / (t1 - t0) if t1 > t0 else v0
        if abs(v - expect) > best:
            best, idx = abs(v - expect), i
    if best <= tol:
        return [pts[0], pts[-1]]
    return _simplify(pts[:idx + 1], tol)[:-1] + _simplify(pts[idx:], tol)


def frame_filter(video: Path, a: float, b: float, size: tuple[int, int], track: Track | None, zoom: float = 1.0,
                 framing: str = "face") -> str:
    """Filter for one span (its t starting at 0) that turns the source picture into `size`.
    framing: face (follow the face), center, or fit (whole picture, blurred bars)."""
    W, H, _ = probe(video)
    ow, oh = size
    if framing == "fit" and abs(W / H - ow / oh) > 0.02:
        return fit(ow, oh)
    if W / H > ow / oh:
        ch = H / zoom
        cw = ch * ow / oh
    else:
        cw = W / zoom
        ch = cw * oh / ow
    cw, ch = int(cw) // 2 * 2, int(ch) // 2 * 2
    if framing == "center" or track is None or not track.found:
        x, y = (W - cw) / 2, (H - ch) / 2
        xe, ye = f"{max(x, 0):.1f}", f"{max(y, 0):.1f}"
    else:
        step = 0.25
        ts = [a + i * step for i in range(int((b - a) / step) + 2)]
        # Face slightly above the middle of the frame (eyes on the upper third, like a cameraman frames it).
        xs = [min(max(track.at(t)[0] * W - cw / 2, 0), W - cw) for t in ts]
        ys = [min(max(track.at(t)[1] * H - ch * 0.40, 0), H - ch) for t in ts]
        rel = [t - a for t in ts]
        xe, ye = _piecewise(rel, xs, 2.0), _piecewise(rel, ys, 2.0)
    crop = f"crop={cw}:{ch}:'{xe}':'{ye}'" if (cw, ch) != (W, H) else "null"
    return f"{crop},scale={ow}:{oh}:flags=lanczos,setsar=1"


def fit(w: int, h: int) -> str:
    """Fit the picture inside w x h. If its shape differs, fill the bars with a blurred, zoomed copy of itself
    instead of black (an upright phone clip inside a landscape edit, or the other way round)."""
    return (f"split[fg][bg];[bg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=30:2[bg2];"
            f"[fg]scale={w}:{h}:force_original_aspect_ratio=decrease[fg2];"
            f"[bg2][fg2]overlay=(W-w)/2:(H-h)/2,setsar=1")


def _label_fit(f: str, tag: str) -> str:
    """fit() uses fixed pad names; give each copy in one graph its own."""
    return re.sub(r"\[(fg|bg|fg2|bg2)\]", lambda m: f"[{m.group(1)}{tag}]", f)


# ---------- captions ----------

STYLES = {
    # name: (font size, uppercase, outline, shadow, box, per-word highlight, line spacing)
    "bold": (86, True, 7, 3, False, True),
    "karaoke": (78, False, 6, 2, False, True),
    "clean": (64, False, 0, 0, True, False),
    "minimal": (58, False, 3, 2, False, False),
}


def _ass_time(t: float) -> str:
    t = max(t, 0)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    cs = int(round((s - int(s)) * 100))
    s = int(s)
    if cs == 100:
        s, cs = s + 1, 0
    return f"{int(h)}:{int(m):02d}:{s:02d}.{cs:02d}"


def _ass_color(hex_color: str, alpha: int = 0) -> str:
    h = (hex_color or "#FACC15").lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        h = "FACC15"
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _esc(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def edit_words(words: list[Word], spans: list[tuple[float, float]]) -> list[Word]:
    """Words that are actually heard in the edit, with their times on the edit's timeline. Fillers are left out."""
    out = []
    offset = 0.0
    for a, b in spans:
        for w in words:
            mid = (w.start + w.end) / 2
            if a <= mid <= b and not is_filler(w):
                out.append(Word(max(w.start, a) - a + offset, min(w.end, b) - a + offset, w.text))
        offset += b - a
    return out


def _groups(words: list[Word], per: int, max_chars: int) -> list[list[Word]]:
    groups, cur = [], []
    for w in words:
        if cur and (len(cur) >= per or w.start - cur[-1].end > 0.45
                    or len(" ".join(x.text for x in cur + [w])) > max_chars):
            groups.append(cur)
            cur = []
        cur.append(w)
        if re.search(r"[.!?…:;]$", w.text) or (per >= 3 and w.text.endswith(",") and len(cur) >= 2):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def _clean(text: str, upper: bool) -> str:
    t = re.sub(r"[.,;:…]+$", "", text)       # keep ? and !, drop trailing . , ; :
    t = _esc(t)
    return t.upper() if upper else t


@dataclass
class CaptionStyle:
    style: str = "bold"
    pos: str = "lower"
    words: int = 3
    color: str = "#FACC15"


def write_captions(words: list[Word], offset: float | None, path: Path, per_line: int = 3,
                   style: CaptionStyle | None = None, hook: str = "", size: tuple[int, int] = (1080, 1920),
                   hook_seconds: float = 2.8) -> None:
    """ASS subtitles. words: in edit time (or source time with offset subtracted, for older callers).
    Bold/karaoke styles show 1-5 words at a time and light up the word being said; clean/minimal show plain lines.
    hook: big text in a box at the top for the first seconds."""
    st = style or CaptionStyle(words=per_line)
    if offset:
        words = [Word(w.start - offset, w.end - offset, w.text) for w in words if not is_filler(w)]
    fs, upper, outline, shadow, box, highlight = STYLES.get(st.style, STYLES["bold"])
    w, h = size
    scale = h / 1920 if h > w else h / 1080 * 0.8
    fs = int(fs * scale)
    align, margin_v = {"lower": (2, int(h * 0.28)), "middle": (5, 0), "top": (8, int(h * 0.17))}.get(st.pos, (2, int(h * 0.28)))
    font = ("Arial Black" if st.style == "bold" else "Arial") if os.name == "nt" else "DejaVu Sans"
    bold = 0 if (os.name == "nt" and st.style == "bold") else -1
    border = 3 if box else 1
    back = "&H64000000" if not box else "&H80000000"
    outline_col = "&H00000000" if not box else "&H80000000"
    hook_fs = int(76 * scale)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{fs},&H00FFFFFF,&H000000FF,{outline_col},{back},{bold},0,0,0,100,100,0,0,{border},{outline if not box else 12},{shadow},{align},{int(w * 0.08)},{int(w * 0.08)},{margin_v},1
Style: Hook,{font},{hook_fs},&H00101010,&H000000FF,&H00FFFFFF,&H00000000,-1,0,0,0,100,100,0,0,3,16,0,8,{int(w * 0.1)},{int(w * 0.1)},{int(h * 0.11)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    hl = _ass_color(st.color)
    dim = "&H60FFFFFF" if st.style == "karaoke" else None
    lines = []
    groups = _groups(words, max(1, int(st.words or 3)), 22 if st.words <= 3 else 30)
    for gi, g in enumerate(groups):
        g_end = g[-1].end
        if gi + 1 < len(groups) and groups[gi + 1][0].start - g_end < 0.35:
            g_end = groups[gi + 1][0].start
        texts = [_clean(x.text, upper) for x in g]
        if not highlight:
            lines.append(f"Dialogue: 0,{_ass_time(g[0].start)},{_ass_time(g_end)},Default,,0,0,0,,{' '.join(texts)}")
            continue
        for k, word in enumerate(g):
            a = word.start if k else g[0].start
            b = g[k + 1].start if k + 1 < len(g) else g_end
            if b - a < 0.02:
                continue
            parts = []
            for j, t in enumerate(texts):
                if j == k:
                    parts.append(f"{{\\c{hl}\\fscx112\\fscy112}}{t}{{\\r}}")
                elif dim and j > k:
                    parts.append(f"{{\\1a&H60&}}{t}{{\\r}}")
                else:
                    parts.append(t)
            pop = "{\\fscx92\\fscy92\\t(0,90,\\fscx100\\fscy100)}" if k == 0 else ""
            lines.append(f"Dialogue: 0,{_ass_time(a)},{_ass_time(b)},Default,,0,0,0,,{pop}{' '.join(parts)}")
    if hook:
        lines.insert(0, f"Dialogue: 1,{_ass_time(0)},{_ass_time(hook_seconds)},Hook,,0,0,0,,"
                        f"{{\\fad(120,250)}}{_esc(hook)}")
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


def words_in(segments: list[Segment], start: float, end: float) -> list[Word]:
    return [w for s in segments for w in s.words if w.start >= start - 0.05 and w.end <= end + 0.05]


# ---------- photos ----------

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff"}


def is_photo(path: Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXT


def normalise_photo(src: Path, out: Path, max_side: int = 2400) -> Path:
    """An upright (EXIF rotation applied), reasonably sized JPEG that ffmpeg can read."""
    import cv2

    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:   # e.g. HEIC: let ffmpeg try (recent builds read it)
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-frames:v", "1", str(out)],
                           capture_output=True, text=True)
        if r.returncode or not out.exists():
            raise RuntimeError(f"Couldn't read the photo {src.name}. Save it as JPG or PNG and try again.")
        img = cv2.imread(str(out), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    f = max_side / max(h, w)
    if f < 1:
        img = cv2.resize(img, (int(w * f) // 2 * 2, int(h * f) // 2 * 2), interpolation=cv2.INTER_AREA)
    else:
        img = img[: h // 2 * 2, : w // 2 * 2]
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


def photo_size(photo: Path) -> tuple[int, int]:
    import cv2

    img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    return img.shape[1], img.shape[0]


def render_photo(photo: Path, seconds: float, out: Path, size: tuple[int, int], fps: int = 30,
                 cover: bool = True, sound: bool = False, k: int = 0) -> None:
    """A slow Ken Burns move over a still photo. cover: fill the frame (crop); otherwise show it whole over a
    blurred copy. sound: add silence so it can be joined with clips that have sound."""
    w, h = size
    n = max(int(seconds * fps), 2)
    pw, ph = photo_size(photo)
    big = f"scale={w * 2}:{h * 2}:force_original_aspect_ratio=increase,crop={w * 2}:{h * 2}" \
        if cover or abs(pw / ph - w / h) < 0.05 else _label_fit(fit(w * 2, h * 2), "p")
    # Alternate zooming in and out (and drifting) so a few photos in a row don't all move the same way.
    zin = k % 2 == 0
    z = f"1+0.10*on/{n}" if zin else f"1.10-0.10*on/{n}"
    dx = ["iw/2-(iw/zoom/2)", "(iw-iw/zoom)*on/" + str(n), "(iw-iw/zoom)*(1-on/" + str(n) + ")"][k % 3]
    vf = f"{big},zoompan=z='{z}':x='{dx}':y='ih/2-(ih/zoom/2)':d={n}:s={w}x{h}:fps={fps},setsar=1,format=yuv420p"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(photo.resolve())]
    if sound:
        cmd += ["-f", "lavfi", "-t", f"{n / fps:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    cmd += ["-vf", vf, "-frames:v", str(n)]
    if sound:
        cmd += ["-map", "0:v", "-map", "1:a", "-r", str(fps)] + encode_args()
    else:
        cmd += ["-an"] + X264 + ["-pix_fmt", "yuv420p"]
    _ff(cmd + [str(out.resolve())], check=True, capture_output=True, text=True)


# ---------- the one cutting function ----------

AUDIO_FX = ("highpass=f=70,acompressor=threshold=-20dB:ratio=2.5:attack=15:release=250:makeup=2,"
            "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000")


@dataclass
class Cutaway:
    at: float          # edit time
    seconds: float
    clip: Path         # pre-rendered photo move (render_photo)


def _lanes(spans: list[tuple[float, float]]) -> list[int]:
    """Spans played out of order (a cold open) need their own read of the source, or ffmpeg would have to hold
    every frame in between in memory. Returns the lane (input) for each span."""
    lanes: list[float] = []
    out = []
    for a, b in spans:
        for i, last in enumerate(lanes):
            if a >= last - 1e-3:
                lanes[i] = b
                out.append(i)
                break
        else:
            lanes.append(b)
            out.append(len(lanes) - 1)
    return out


def render_edit(video: Path, spans: list[tuple[float, float]], out: Path, size: tuple[int, int], *,
                framing: str = "face", zooms: list[float] | None = None, track: Track | None = None,
                ass: Path | None = None, cutaways: list[Cutaway] | None = None, fps: int | None = None,
                level: bool = True, workdir: Path | None = None) -> None:
    """Play `spans` of `video` back to back into `size`, with fades at the cuts and the extras described above."""
    workdir = workdir or out.parent
    spans = [(max(a, 0.0), b) for a, b in spans if b - a > 0.05]
    if not spans:
        raise RuntimeError("nothing to cut")
    fps = fps or frame_rate(video)
    zooms = zooms or [1.0] * len(spans)
    sound = has_audio(video)
    lane_of = _lanes(spans)
    n_lanes = max(lane_of) + 1
    head = ["ffmpeg", "-y", "-loglevel", "error"]
    seeks = []
    for L in range(n_lanes):
        mine = [s for s, l in zip(spans, lane_of) if l == L]
        ss = max(min(a for a, _ in mine) - 1.0, 0.0)
        to = max(b for _, b in mine) + 0.5
        seeks.append(ss)
        # With an NVIDIA card, the card also decodes the source (phone HEVC is heavy on the processor); frames come
        # back to the processor for cropping and captions. Falls back to all-processor if anything fails.
        head += (HWDEC if gpu_encoder() else []) + ["-ss", f"{ss:.3f}", "-to", f"{to:.3f}", "-i", str(Path(video).resolve())]
    extra = n_lanes
    total = sum(b - a for a, b in spans)
    if not sound:
        head += ["-f", "lavfi", "-t", f"{total + 1:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        silence_in = extra
        extra += 1
    g = []
    for L in range(n_lanes):
        k = lane_of.count(L)
        idx = [i for i, l in enumerate(lane_of) if l == L]
        if k == 1:
            g.append(f"[{L}:v]null[v{idx[0]}]")
            if sound:
                g.append(f"[{L}:a]anull[a{idx[0]}]")
        else:
            g.append(f"[{L}:v]split={k}" + "".join(f"[v{i}]" for i in idx))
            if sound:
                g.append(f"[{L}:a]asplit={k}" + "".join(f"[a{i}]" for i in idx))
    for i, ((a, b), L) in enumerate(zip(spans, lane_of)):
        ra, rb = a - seeks[L], b - seeks[L]
        ff = _label_fit(frame_filter(video, a, b, size, track, zooms[i], framing), f"s{i}")
        g.append(f"[v{i}]trim=start={ra:.3f}:end={rb:.3f},setpts=PTS-STARTPTS,fps={fps},{ff}[p{i}]")
        d = b - a
        fade = min(0.02, d / 4)
        if sound:
            g.append(f"[a{i}]atrim=start={ra:.3f}:end={rb:.3f},asetpts=PTS-STARTPTS,aresample=48000,"
                     f"aformat=channel_layouts=stereo,afade=t=in:d={fade:.3f},"
                     f"afade=t=out:st={max(d - fade * 1.5, 0):.3f}:d={fade * 1.5:.3f}[q{i}]")
    if not sound:
        g.append(f"[{silence_in}:a]asplit={len(spans)}" + "".join(f"[z{i}]" for i in range(len(spans))) if len(spans) > 1
                 else f"[{silence_in}:a]anull[z0]")
        for i, (a, b) in enumerate(spans):
            g.append(f"[z{i}]atrim=duration={b - a:.3f},asetpts=PTS-STARTPTS[q{i}]")
    g.append("".join(f"[p{i}][q{i}]" for i in range(len(spans))) + f"concat=n={len(spans)}:v=1:a=1[cv][ca]")
    cur = "cv"
    for j, c in enumerate(cutaways or []):
        head += ["-i", str(c.clip.resolve())]
        fo = min(0.2, c.seconds / 4)
        g.append(f"[{extra}:v]format=yuva420p,fade=t=in:st=0:d={fo:.2f}:alpha=1,"
                 f"fade=t=out:st={c.seconds - fo:.2f}:d={fo:.2f}:alpha=1,setpts=PTS-STARTPTS+{c.at:.3f}/TB[ph{j}]")
        g.append(f"[{cur}][ph{j}]overlay=eof_action=pass:enable='between(t,{c.at:.3f},{c.at + c.seconds:.3f})'[cw{j}]")
        cur = f"cw{j}"
        extra += 1
    if ass is not None:
        # Filter arguments treat ':' as a separator, so a Windows path like C:/... breaks the ass filter.
        # ffmpeg runs in the subtitle file's folder and gets it by bare name instead.
        g.append(f"[{cur}]ass={ass.name}[vout]")
    else:
        g.append(f"[{cur}]null[vout]")
    g.append(f"[ca]{AUDIO_FX}[aout]" if level and sound else "[ca]anull[aout]")
    _run_encode(head, ";\n".join(g), ["-map", "[vout]", "-map", "[aout]"], out,
                workdir / f"{out.stem}_filter.txt", cwd=ass.resolve().parent if ass is not None else None)


def punch_ins(spans: list[tuple[float, float]], zoom: float = 1.12, min_len: float = 1.2) -> list[float]:
    """Alternate between normal and punched-in framing at jump cuts (not on very short pieces, where it'd flicker)."""
    out, z = [], 1.0
    for i, (a, b) in enumerate(spans):
        if i and b - a >= min_len:
            z = zoom if z == 1.0 else 1.0
        out.append(z)
    return out


def join(pieces: list[Path], out: Path, workdir: Path) -> None:
    """Join normalised pieces end to end (re-encoded, so the joins stay in sync)."""
    if len(pieces) == 1:
        os.replace(pieces[0], out)
        return
    if concat_copy(pieces, out, workdir):
        return
    graph = "".join(f"[{i}:v][{i}:a]" for i in range(len(pieces))) + f"concat=n={len(pieces)}:v=1:a=1[v][a]"
    head = ["ffmpeg", "-y", "-loglevel", "error"]
    for p in pieces:
        head += ["-i", str(p.resolve())]
    _run_encode(head, graph, ["-map", "[v]", "-map", "[a]"], out, workdir / "join_filter.txt")


def add_music(video: Path, music: Path, out: Path) -> None:
    """Replace the sound with a music track (looped if short), fading in and out, levelled like the rest."""
    _, _, dur = probe(video)
    fade = min(1.5, dur / 4)
    _ff(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video.resolve()), "-stream_loop", "-1", "-i", str(music.resolve()),
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-t", f"{dur:.3f}",
         "-af", f"loudnorm=I=-16:TP=-1.5,aresample=48000,afade=t=in:d=0.3,"
                f"afade=t=out:st={max(dur - fade, 0):.3f}:d={fade:.3f}",
         ] + AUDIO_OUT + ["-movflags", "+faststart", str(out.resolve())],
        check=True, capture_output=True, text=True,
    )


def merge_spans(spans: list[tuple[float, float]], gap: float = 0.08) -> list[tuple[float, float]]:
    """Sorted, non-overlapping; pieces closer than `gap` are joined into one."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def keep_intervals(segments: list[Segment], drop_ids: set[int], duration: float,
                   pad_before: float = 0.15, pad_after: float = 0.3, max_gap: float = 0.5) -> list[tuple[float, float]]:
    """Older segment-based long-form trim (kept for the command line); the pipeline now cuts on sentences."""
    spans = []
    for s in segments:
        if s.id in drop_ids:
            continue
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
        if b <= a:
            continue
        if merged and a - merged[-1][1] <= max_gap:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def longform_size(video: Path, max_side: int = 1920) -> tuple[int, int]:
    W, H, _ = probe(video)
    f = min(1.0, max_side / max(W, H))
    return int(W * f) // 2 * 2, int(H * f) // 2 * 2
