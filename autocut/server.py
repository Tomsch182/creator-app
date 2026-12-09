"""Local Creator App: serves the app in your browser and cuts uploaded videos on this computer.

    python -m autocut.server            # opens http://localhost:8765

Only listens on this computer (127.0.0.1). Videos and drafts are kept in ./library/.
Approving a draft posts it to the accounts connected under Connect accounts (see autocut/social.py).
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urlparse

from . import social
from .pipeline import Options, run

ROOT = Path(__file__).resolve().parent.parent          # repo folder: index.html, support.js
LIBRARY = ROOT / "library"
KEY_FILE = ROOT / "claude_key.txt"
STATIC = {"/": "index.html", "/index.html": "index.html", "/support.js": "support.js"}
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
DRAFT_FIELDS = {"status", "title", "caption", "priv"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}

_lock = threading.Lock()
_queue: "queue.Queue[str]" = queue.Queue()
_posts: "queue.Queue[tuple[str, str, str]]" = queue.Queue()   # (job id, draft id, platform)
PORT = 8765


# ---------- job storage ----------

def job_dir(job_id: str) -> Path:
    if not SAFE_NAME.match(job_id):
        raise KeyError(job_id)
    d = LIBRARY / job_id
    if not (d / "job.json").exists():
        raise KeyError(job_id)
    return d


def load(job_id: str) -> dict:
    return json.loads((job_dir(job_id) / "job.json").read_text(encoding="utf-8"))


def save(job: dict) -> None:
    d = LIBRARY / job["id"]
    tmp = d / "job.json.tmp"
    tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
    os.replace(tmp, d / "job.json")


def update(job_id: str, **patch) -> dict:
    with _lock:
        job = load(job_id)
        job.update(patch)
        save(job)
        return job


def all_jobs() -> list[dict]:
    jobs = []
    if LIBRARY.exists():
        for f in LIBRARY.glob("*/job.json"):
            try:
                jobs.append(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
    return sorted(jobs, key=lambda j: j.get("created", 0), reverse=True)


# ---------- background worker: one video at a time ----------

def worker() -> None:
    while True:
        job_id = _queue.get()
        try:
            job = load(job_id)
            opts = Options(**job["options"])
            d = LIBRARY / job_id
            update(job_id, status="running", step=1, step_label="Transcribing", started=time.time())
            result = run(d / job["source"], d, opts,
                         lambda step, label: update(job_id, step=step, step_label=label), name=job["name"])
            for dr in result["drafts"]:
                dr.update(status="pending", priv="")
            update(job_id, status="done", step=5, step_label="Done", finished=time.time(), **result)
        except Exception as e:  # show the error in the app instead of dying
            traceback.print_exc()
            msg = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"
            if getattr(e, "stderr", None):
                msg = "ffmpeg failed: " + str(e.stderr).strip()[-400:]
            update(job_id, status="error", error=msg[:500])


def recover() -> None:
    """Jobs interrupted by closing the app go back in the queue."""
    for job in reversed(all_jobs()):
        if job.get("status") in ("queued", "running"):
            update(job["id"], status="queued", step=0, step_label="Waiting")
            _queue.put(job["id"])


# ---------- background poster: one upload at a time ----------

def set_post(job_id: str, draft_id: str, platform: str, **fields) -> None:
    with _lock:
        job = load(job_id)
        for dr in job["drafts"]:
            if dr["id"] == draft_id:
                posts = dr.setdefault("posts", {})
                posts[platform] = dict(posts.get(platform) or {}, **fields)
        save(job)


def poster() -> None:
    while True:
        job_id, draft_id, platform = _posts.get()
        try:
            job = load(job_id)
            dr = next(d for d in job["drafts"] if d["id"] == draft_id)
            set_post(job_id, draft_id, platform, status="posting", error="", note="")
            res = social.publish(platform, LIBRARY / job_id / dr["file"], dr.get("title", ""),
                                 dr.get("caption", ""), dr.get("kind") != "Long-form", float(dr.get("seconds") or 0))
            set_post(job_id, draft_id, platform, status="done", url=res.get("url", ""), note=res.get("note", ""),
                     at=time.time())
            print(f"Posted {draft_id} to {platform}: {res.get('url') or res.get('note')}")
        except Exception as e:
            if not isinstance(e, social.SocialError):
                traceback.print_exc()
            msg = str(e) if isinstance(e, social.SocialError) else f"{type(e).__name__}: {e}"
            try:
                set_post(job_id, draft_id, platform, status="error", error=msg[:400])
            except Exception:
                traceback.print_exc()


def recover_posts() -> None:
    """Uploads cut off by closing the app are not retried on their own (that could post twice)."""
    for job in all_jobs():
        for dr in job.get("drafts") or []:
            for platform, post in (dr.get("posts") or {}).items():
                if post.get("status") in ("queued", "posting"):
                    set_post(job["id"], dr["id"], platform, status="error",
                             error="The app was closed while posting. Check the platform, then press Retry if "
                                   "it isn't there.")


def load_key() -> None:
    if KEY_FILE.exists() and not os.environ.get("ANTHROPIC_API_KEY"):
        key = KEY_FILE.read_text(encoding="utf-8").strip()
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key


# ---------- HTTP ----------

class Server(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR lets a second copy bind the same port and the old copy keeps answering.
    allow_reuse_address = os.name != "nt"
    allow_reuse_port = False
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    server_version = "CreatorApp/0.1"

    def log_message(self, fmt, *args):  # quieter console
        if not self.path.startswith("/api/jobs") or self.command != "GET":
            super().log_message(fmt, *args)

    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def fail(self, status, msg):
        self.send_json({"error": msg}, status)

    def read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            raise ValueError("too large")
        return json.loads(self.rfile.read(n) or b"{}")

    # GET
    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        try:
            if path in STATIC:
                return self.send_file(ROOT / STATIC[path])
            if path == "/api/health":
                return self.send_json({"ok": True, "claude_key": bool(os.environ.get("ANTHROPIC_API_KEY"))})
            if path == "/api/jobs":
                return self.send_json({"jobs": all_jobs()})
            if path == "/api/social":
                st = social.status()
                st["redirects"] = {p: social.redirect_uri(p, PORT) for p in social.PLATFORMS}
                return self.send_json(st)
            m = re.fullmatch(r"/oauth/([a-z]+)/(start|callback)", path)
            if m and m.group(1) in social.PLATFORMS:
                return self.oauth(m.group(1), m.group(2), {k: v[0] for k, v in parse_qs(url.query).items()})
            m = re.fullmatch(r"/api/jobs/([^/]+)", path)
            if m:
                return self.send_json(load(m.group(1)))
            m = re.fullmatch(r"/media/([^/]+)/([^/]+)", path)
            if m:
                name = unquote(m.group(2))
                if not SAFE_NAME.match(name) or not name.endswith(".mp4"):
                    return self.fail(404, "not found")
                return self.send_file(job_dir(m.group(1)) / name, download="download" in parse_qs(url.query))
            self.fail(404, "not found")
        except KeyError:
            self.fail(404, "not found")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def redirect(self, location: str):
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def oauth(self, platform: str, step: str, query: dict):
        home = f"http://localhost:{PORT}/"
        label = {"youtube": "YouTube", "facebook": "Facebook", "instagram": "Instagram", "tiktok": "TikTok"}[platform]
        try:
            if step == "start":
                return self.redirect(social.auth_url(platform, PORT))
            name = social.finish_auth(platform, query, PORT)
            print(f"Connected {platform} as {name}")
            return self.redirect(home + "?" + urlencode({"connected": platform}))
        except social.SocialError as e:
            return self.redirect(home + "?" + urlencode({"social_error": f"{label}: {e}"}))
        except Exception as e:
            traceback.print_exc()
            return self.redirect(home + "?" + urlencode({"social_error": f"{label}: {type(e).__name__}: {e}"}))

    def send_file(self, f: Path, download=False):
        if not f.is_file():
            return self.fail(404, "not found")
        size = f.stat().st_size
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(size - int(m.group(2)), 0)
            if start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{f.name}"')
        self.end_headers()
        with f.open("rb") as fh:
            fh.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = fh.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    # POST
    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/jobs":
                return self.upload()
            m = re.fullmatch(r"/api/jobs/([^/]+)/drafts/([^/]+)", path)
            if m:
                return self.edit_draft(m.group(1), m.group(2))
            m = re.fullmatch(r"/api/jobs/([^/]+)/drafts/([^/]+)/publish", path)
            if m:
                return self.publish(m.group(1), m.group(2))
            if path == "/api/social/keys":
                b = self.read_json()
                social.save_keys(str(b.get("section", "")), str(b.get("client_id", "")),
                                 str(b.get("client_secret", "")))
                return self.send_json(social.status())
            if path == "/api/social/prefs":
                b = self.read_json()
                social.save_prefs(**{k: str(v) for k, v in b.items() if k in ("youtube_privacy",)})
                return self.send_json(social.status())
            m = re.fullmatch(r"/api/social/([a-z]+)/(disconnect|choose)", path)
            if m and m.group(1) in social.PLATFORMS:
                if m.group(2) == "disconnect":
                    social.disconnect(m.group(1))
                else:
                    social.choose_account(m.group(1), int(self.read_json().get("index", -1)))
                return self.send_json(social.status())
            m = re.fullmatch(r"/api/jobs/([^/]+)/retry", path)
            if m:
                job = update(m.group(1), status="queued", step=0, step_label="Waiting", error="")
                _queue.put(job["id"])
                return self.send_json(job)
            if path == "/api/key":
                key = str(self.read_json().get("key", "")).strip()
                KEY_FILE.write_text(key, encoding="utf-8")
                if key:
                    os.environ["ANTHROPIC_API_KEY"] = key
                else:
                    os.environ.pop("ANTHROPIC_API_KEY", None)
                return self.send_json({"ok": True, "claude_key": bool(key)})
            self.fail(404, "not found")
        except KeyError:
            self.fail(404, "not found")
        except ValueError as e:
            self.fail(400, str(e))

    def do_DELETE(self):
        m = re.fullmatch(r"/api/jobs/([^/]+)", urlparse(self.path).path)
        try:
            if not m:
                return self.fail(404, "not found")
            d = job_dir(m.group(1))
            if load(m.group(1)).get("status") == "running":
                return self.fail(409, "still processing")
            shutil.rmtree(d)
            self.send_json({"ok": True})
        except KeyError:
            self.fail(404, "not found")

    def upload(self):
        name = Path(unquote(self.headers.get("X-Filename") or "upload.mp4")).name
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_EXT:
            return self.fail(400, f"Not a video file I can read ({ext or 'no extension'}). Use MP4 or MOV.")
        size = int(self.headers.get("Content-Length") or 0)
        if size <= 0:
            return self.fail(411, "empty upload")
        try:
            opts = Options(**json.loads(unquote(self.headers.get("X-Options") or "{}")))
        except (TypeError, ValueError) as e:
            return self.fail(400, f"bad options: {e}")
        job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        d = LIBRARY / job_id
        d.mkdir(parents=True)
        src = "source" + ext
        left = size
        with (d / src).open("wb") as fh:
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                fh.write(chunk)
                left -= len(chunk)
        if left:
            shutil.rmtree(d, ignore_errors=True)
            return self.fail(400, "upload was cut off")
        job = {"id": job_id, "name": name, "size": size, "created": time.time(), "source": src,
               "options": opts.__dict__, "status": "queued", "step": 0, "step_label": "Waiting",
               "error": "", "drafts": []}
        with _lock:
            save(job)
        _queue.put(job_id)
        self.send_json(job, 201)

    def publish(self, job_id, draft_id):
        wanted = self.read_json().get("platforms") or []
        st = social.status()
        with _lock:
            job = load(job_id)
            dr = next((d for d in job["drafts"] if d["id"] == draft_id), None)
            if dr is None:
                return self.fail(404, "no such draft")
            posts = dr.setdefault("posts", {})
            queued = []
            for p in wanted:
                if p not in social.PLATFORMS or not st[p]["connected"]:
                    continue
                if (posts.get(p) or {}).get("status") in ("queued", "posting", "done"):
                    continue          # never post the same draft twice to one platform
                posts[p] = {"status": "queued"}
                queued.append(p)
            save(job)
        for p in queued:
            _posts.put((job_id, draft_id, p))
        self.send_json(dr)

    def edit_draft(self, job_id, draft_id):
        patch = {k: v for k, v in self.read_json().items() if k in DRAFT_FIELDS and isinstance(v, str)}
        with _lock:
            job = load(job_id)
            for dr in job["drafts"]:
                if dr["id"] == draft_id:
                    dr.update(patch)
                    save(job)
                    return self.send_json(dr)
        self.fail(404, "no such draft")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    global PORT
    PORT = args.port

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("ffmpeg is not installed or not on PATH. On Windows: winget install Gyan.FFmpeg, "
                         "then close this window and start the app again.")
    LIBRARY.mkdir(exist_ok=True)
    load_key()
    recover()
    recover_posts()
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=poster, daemon=True).start()
    try:
        httpd = Server(("127.0.0.1", args.port), Handler)
    except OSError:
        raise SystemExit(f"Port {args.port} is busy: the app is probably already running in another window. "
                         "Close that window and start the app again.")
    url = f"http://localhost:{args.port}/"
    print(f"Creator App is running at {url}  (keep this window open; close it to stop the app)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
