"""Local Creator App: serves the app in your browser and cuts uploaded videos on this computer.

    python -m autocut.server            # opens http://localhost:8765

Listens on this computer only (add --lan to let phones on your Wi-Fi in; they pair once with the code printed in the
window). Videos and drafts are kept in ./library/.
Approving a draft posts it to the accounts connected under Connect accounts (see autocut/social.py).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import mimetypes
import os
import queue
import re
import secrets
import socket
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

from . import describe, growth, music, social, tunnel
from .pipeline import options_from, run_many
from .render import IMAGE_EXT
from . import cancel

ROOT = Path(__file__).resolve().parent.parent          # repo folder: index.html, support.js
LIBRARY = ROOT / "library"
KEY_FILE = ROOT / "claude_key.txt"
MUSIC_DIR = LIBRARY / "music"            # your own track (Settings), used when "My own track" is picked
MUSIC_LIB = LIBRARY / "music-library"    # built-in free tracks by mood, downloaded once (autocut/music.py)
MAX_FILES = 30                           # videos in one upload
STATIC = {"/": "index.html", "/index.html": "index.html", "/support.js": "support.js", "/sw.js": "sw.js",
          "/manifest.webmanifest": "manifest.webmanifest", "/icon-192.png": "icon-192.png",
          "/icon-512.png": "icon-512.png", "/logo.svg": "logo.svg", "/favicon-32.png": "favicon-32.png",
          "/favicon-64.png": "favicon-64.png", "/apple-touch-icon.png": "apple-touch-icon.png"}
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
DRAFT_FIELDS = {"status", "title", "caption", "description", "hashtags", "priv", "fav"}  # fav: "1" or ""
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}

PAIR_FILE = LIBRARY / "pairing.json"
SETTINGS_FILE = LIBRARY / "settings.json"   # the app's Settings screen; shared by the web app and the phone app
VOICE_FILE = LIBRARY / "voice.json"
GROWTH_FILE = LIBRARY / "growth.json"       # views summary: learned posting times, median views, last check
# Cloud mode (for a future hosted version): nobody counts as "this computer"; every phone or browser must pair once, with the
# code from CREATOR_PAIR_CODE.
CLOUD = os.environ.get("CREATOR_CLOUD") == "1"
OPEN_PATHS = {"/api/hello", "/pair", "/manifest.webmanifest", "/icon-192.png", "/icon-512.png", "/sw.js", "/logo.svg",
              "/favicon-32.png", "/favicon-64.png", "/apple-touch-icon.png"}            # reachable before pairing (discovery + the pairing form)
_posts: "queue.Queue[tuple[str, str, str]]" = queue.Queue()   # (job id, draft id, platform)
PORT = 8765
# Requests from the internet arrive through a Cloudflare tunnel: cloudflared (started by this app, see tunnel.py) passes
# them to this second port, which listens on this computer only. Nothing arriving there counts as "this computer", and
# pairing is off there: a phone pairs once on home Wi-Fi and then carries the long random key (token) to the tunnel.
REMOTE_PORT = 8766
REMOTE_MAX_BODY = 90 * 1024 * 1024   # Cloudflare refuses request bodies over 100 MB; uploads go in 8 MB pieces

# ---------- job storage ----------
# Job records and the video files live in LIBRARY on this computer. A hosted version can swap
# in a backend that keeps records in a shared store and runs each job on its own machine.

class LocalBackend:
    """Everything on this computer: job.json files, and one worker thread that cuts one video at a time."""

    def __init__(self):
        self.queue: "queue.Queue[str]" = queue.Queue()

    def read(self, job_id: str) -> dict | None:
        f = LIBRARY / job_id / "job.json"
        for attempt in range(5):     # Windows: a read can fail for a moment while another thread replaces the file
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                if not (LIBRARY / job_id).is_dir():
                    return None
                time.sleep(0.05 * (attempt + 1))
        return None

    def write(self, job: dict) -> None:
        d = LIBRARY / job["id"]
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
        for attempt in range(5):     # Windows refuses the swap while a reader has job.json open; try again shortly
            try:
                os.replace(tmp, d / "job.json")
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))

    def list(self) -> list[dict]:
        jobs = []
        if LIBRARY.exists():
            for f in LIBRARY.glob("*/job.json"):
                try:
                    jobs.append(json.loads(f.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    pass
        return jobs

    def delete(self, job_id: str) -> None:
        shutil.rmtree(LIBRARY / job_id)

    def enqueue(self, job_id: str) -> None:
        self.queue.put(job_id)

    def start(self) -> None:
        cancel.install()
        recover()
        threading.Thread(target=self.run_worker, name=cancel.WORKER_NAME, daemon=True).start()

    def run_worker(self) -> None:
        while True:
            process_job(self.queue.get())

    def files_written(self) -> None:
        """Called after writing files other machines must see (cloud: commit the shared disk)."""

    def using_files(self):
        """Wraps any open file on the shared disk (cloud: the disk can't refresh while files are open)."""
        return contextlib.nullcontext()

    def file_missing(self, path: Path) -> bool:
        """A file another machine wrote isn't here yet: refresh and say whether it appeared (cloud only)."""
        return False


BACKEND = LocalBackend()
_lock = threading.Lock()


def job_dir(job_id: str) -> Path:
    if not SAFE_NAME.match(job_id) or BACKEND.read(job_id) is None:
        raise KeyError(job_id)
    return LIBRARY / job_id


def load(job_id: str) -> dict:
    job = BACKEND.read(job_id) if SAFE_NAME.match(job_id) else None
    if job is None:
        raise KeyError(job_id)
    return job


def save(job: dict) -> None:
    BACKEND.write(job)


def update(job_id: str, **patch) -> dict:
    with _lock:
        job = load(job_id)
        job.update(patch)
        save(job)
        return job


def all_jobs() -> list[dict]:
    jobs = [j for j in BACKEND.list() if j.get("status") != "uploading" or time.time() - j.get("created", 0) < 86400]
    return sorted(jobs, key=lambda j: j.get("created", 0), reverse=True)


# ---------- cutting one video ----------

def process_job(job_id: str) -> None:
    try:
        if load(job_id).get("status") != "queued":   # cancelled (or deleted) while it waited, or queued twice
            return
    except KeyError:
        return
    cancel.begin(job_id)
    try:
        cut_job(job_id)
    except cancel.Cancelled:
        stopped(job_id)
    except Exception as e:  # show the error in the app instead of dying
        if cancel.wanted(job_id):     # a killed ffmpeg fails with an error; that's the cancel, not a fault
            stopped(job_id)
        else:
            traceback.print_exc()
            msg = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"
            if getattr(e, "stderr", None):
                msg = "ffmpeg failed: " + str(e.stderr).strip()[-400:]
            update(job_id, status="error", error=msg[:500])
    finally:
        cancel.end(job_id)


def stopped(job_id: str) -> None:
    """A cancelled cut: remove what it made so far, keep the uploaded videos (and finished transcripts, so Try again
    skips that part) and mark the job cancelled."""
    print(f"Cancelled {job_id}.")
    try:
        job = load(job_id)
    except KeyError:
        return
    clean_partial(job)
    update(job_id, status="cancelled", step=0, step_label="Cancelled", step_pct=None, error="", drafts=[],
           cancelled=time.time())


def clean_partial(job: dict) -> None:
    d = LIBRARY / job["id"]
    keep = {"job.json"} | {s["file"] for s in sources(job)}
    for attempt in range(5):     # Windows: a just-killed ffmpeg can hold its file for a moment
        left = False
        for f in list(d.iterdir()) if d.exists() else []:
            if f.name in keep:
                continue
            if f.is_dir():
                for g in sorted(f.rglob("*"), key=lambda x: len(x.parts), reverse=True):
                    if g.name == "transcript.json":
                        continue
                    with contextlib.suppress(OSError):
                        g.unlink() if g.is_file() else g.rmdir()
                    left = left or g.exists()
            else:
                with contextlib.suppress(OSError):
                    f.unlink()
                left = left or f.exists()
        if not left:
            return
        time.sleep(0.5)


def cut_job(job_id: str) -> None:
    job = load(job_id)
    opts = options_from(job["options"])
    d = LIBRARY / job_id
    now = time.time()
    update(job_id, status="running", step=1, step_label="Transcribing", step_pct=0, step_started=now, started=now)
    videos = [(d / s["file"], s["name"]) for s in sources(job)]
    last = {"step": 1, "label": "Transcribing", "pct": 0, "at": 0.0}

    def progress(step, label, frac=None):
        """How far the current step is (0-100), saved at most every second or so, plus every step change."""
        cancel.check()
        pct = None if frac is None else max(0, min(100, int(frac * 100)))
        new_step = step != last["step"]
        if not new_step and label == last["label"] and (pct is None or pct == last["pct"] or time.time() - last["at"] < 1):
            return
        patch = {"step": step, "step_label": label}
        if pct is not None or new_step:
            patch["step_pct"] = pct
        if new_step:
            patch["step_started"] = time.time()
        last.update(step=step, label=label, pct=pct if pct is not None else last["pct"], at=time.time())
        update(job_id, **patch)

    shutil.rmtree(d / ".work" / "no-music", ignore_errors=True)   # cutting again: old versions without music go
    result = run_many(videos, d, opts, progress)   # music goes on after the texts, which pick its mood
    for dr in result["drafts"]:
        dr.update(status="pending", priv="")
    cancel.check()
    update(job_id, step=5, step_label="Writing descriptions and hashtags", step_pct=None, step_started=time.time())
    for dr in result["drafts"]:
        dr.setdefault("picker", result.get("plan_source"))
    copy = write_copy(result["drafts"], d)
    for dr in result["drafts"]:   # teasers keep the call to action, whatever the texts say
        cta = (dr.get("cta") or "").strip()
        if cta:
            for k in ("caption", "description"):
                if dr.get(k) is not None and cta.lower() not in str(dr.get(k)).lower():
                    dr[k] = (str(dr.get(k) or "").rstrip() + "\n\n" + cta).strip()
    for dr in result["drafts"]:   # YouTube chapters on the long-form, on the edited timeline
        if dr.get("chapters") and dr.get("description") is not None and "0:00" not in dr["description"]:
            dr["description"] = (dr["description"].rstrip() + "\n\n" + dr["chapters"]).strip()
    result.update(copy_source=copy["source"], copy_note=copy["note"])
    cancel.check()
    if opts.music:
        update(job_id, step=5, step_label="Adding music", step_pct=None)
        add_job_music(job_id, result["drafts"], d, opts)
        cancel.check()
    BACKEND.files_written()
    update(job_id, status="done", step=6, step_label="Done", finished=time.time(), **result)


# ---------- music ----------

def music_choice(dr: dict, choice: str, d: Path, volume, avoid: set[str] = frozenset()) -> None:
    """Give one draft's video this music and record it on the draft. choice: "lib:<track id>", "auto" (a library
    track for the draft's mood), "mine" (your own track) or "" (no music). Raises RuntimeError with a readable message."""
    mine = music_file()
    track = None
    if choice == "mine":
        if not mine:
            raise RuntimeError("There is no music track of your own yet. Add one in Settings.")
        files, info = [mine], {"track": "mine", "name": mine.stem.replace("_", " ")}
    elif choice == "auto" or choice.startswith("lib:"):
        mood = dr.get("mood") or music.guess_mood(dr)
        track = music.BY_ID.get(choice[4:]) if choice.startswith("lib:") else None
        if choice.startswith("lib:") and track is None:
            raise RuntimeError("Unknown music track.")
        shelf = [track] if track else [t for t in music.CATALOG if t.mood == mood]
        if not any(music.ready(MUSIC_LIB, t) for t in shelf):           # not downloaded yet: fetch that mood now
            errs = music.ensure(MUSIC_LIB, {track.mood if track else mood})
            if track and not music.ready(MUSIC_LIB, track):
                raise RuntimeError("Could not download the track: " + (errs[0] if errs else "unknown error"))
        track = track or music.pick(MUSIC_LIB, mood, dr["id"] + str(d.name), avoid)
        if track is None:
            raise RuntimeError("The music library could not be downloaded. Is the internet connected?")
        files = music.playlist(MUSIC_LIB, track)
        info = {"track": "lib:" + track.id, "name": track.title, "mood": track.mood}
    elif choice == "":
        files, info = [], {"track": "", "name": ""}
    else:
        raise RuntimeError("Unknown music choice.")
    volume = music.volume_of(volume)
    music.set_track(d / dr["file"], files, bool(dr.get("speech", True)), volume)
    if files:
        info["volume"] = volume
    dr.update(music=info, music_v=int(dr.get("music_v") or 0) + 1)


def add_job_music(job_id: str, drafts: list[dict], d: Path, opts) -> None:
    """After cutting: music under the job's drafts, as Settings say. A failure leaves that draft without music."""
    choice = "mine" if opts.music_source == "mine" and music_file() else "auto"
    used: set[str] = set()
    for dr in drafts:
        if opts.music_where == "silent" and dr.get("speech", True):
            continue
        pick = dr.get("music_pick") or ""
        this = choice
        if choice == "auto" and pick == "none":       # Claude: the clip's own sound should carry it
            dr["music"] = {"track": "", "name": ""}
            dr["music_note"] = "Left without music: " + (dr.get("music_reason") or "its own sound carries it") + "."
            continue
        if choice == "auto" and pick in music.BY_ID and pick not in used:
            this = "lib:" + pick                       # the track Claude picked from what the video shows
        try:
            music_choice(dr, this, d, job_volume(opts.__dict__), used)
            used.add((dr.get("music") or {}).get("track", "")[4:])
        except Exception as e:
            traceback.print_exc()
            dr["music_note"] = f"No music added: {e}"[:300]


def job_volume(options: dict) -> int:
    """The job's music volume; jobs from before the volume setting have music_level instead."""
    if options.get("music_level") and options.get("music_volume") in (None, 20):
        return music.volume_of(options["music_level"])
    return music.volume_of(options.get("music_volume", music.DEFAULT_VOLUME))


def change_music(job_id: str, draft_id: str, choice: str, volume=None) -> None:
    """Review's music picker, in the background: mix the new track (or the same track at a new volume), then save."""
    d = LIBRARY / job_id
    err = ""
    try:
        job = load(job_id)
        dr = dict(next(x for x in job["drafts"] if x["id"] == draft_id))
        cur = dr.get("music") or {}
        if volume is None:
            volume = cur.get("volume") or job_volume(job.get("options") or {})
        if choice == "same":
            choice = cur.get("track", "")
        music_choice(dr, choice, d, volume)
    except Exception as e:
        traceback.print_exc()
        err = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"
    with _lock:
        job = load(job_id)
        for x in job["drafts"]:
            if x["id"] == draft_id:
                if not err:
                    x.update({k: dr[k] for k in ("music", "music_v")})
                x.update(music_busy=False, music_note=("Could not change the music: " + err)[:300] if err else "")
        save(job)
    BACKEND.files_written()


def sources(job: dict) -> list[dict]:
    """The job's videos, in order. Jobs from before multi-video uploads have just "source"."""
    return job.get("sources") or [{"file": job["source"], "name": job["name"], "size": job.get("size", 0)}]


def music_file() -> Path | None:
    files = sorted(MUSIC_DIR.glob("*")) if MUSIC_DIR.exists() else []
    return files[0] if files else None


def _read(f: Path) -> dict:
    try:
        v = json.loads(f.read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def load_voice() -> dict:
    """How the texts should sound. The Settings screen (library/settings.json) wins over onboarding (voice.json)."""
    v, st = _read(VOICE_FILE), _read(LIBRARY / "settings.json")
    return {"about": str(st.get("channel") or v.get("about") or "")[:1000],
            "tags": str(st.get("hashtags") or v.get("tags") or "")[:300],
            "tone": str(st.get("titleTone") or ""), "emoji": st.get("emoji"),
            "lang": str(st.get("textLang") or "video"),
            "speech_lang": str(st.get("language") or "")}            # Whisper's language setting ("auto" = detect)


def write_copy(drafts: list[dict], d: Path) -> dict:
    """Descriptions and hashtags never stop a finished cut: on any failure the drafts keep plain text."""
    try:
        return describe.add_copy(drafts, d, load_voice())
    except Exception as e:
        traceback.print_exc()
        for dr in drafts:
            dr.setdefault("description", ""), dr.setdefault("hashtags", "")
        return {"source": "none", "note": f"{type(e).__name__}: {e}"[:300]}


def rewrite_copy(job_id: str) -> None:
    """Write the texts again (e.g. after adding a Claude key). Drafts already posted somewhere keep theirs."""
    try:
        job = load(job_id)
        todo = [dr for dr in job["drafts"] if not dr.get("posts")]
        copy = write_copy(todo, LIBRARY / job_id)
        with _lock:
            job = load(job_id)
            new = {dr["id"]: dr for dr in todo}
            for dr in job["drafts"]:
                if dr["id"] in new and not dr.get("posts"):
                    for k in ("title", "caption", "description", "hashtags", "copy_source"):
                        dr[k] = new[dr["id"]].get(k, dr.get(k, ""))
            job.update(copy_source=copy["source"], copy_note=copy["note"], rewriting=False)
            save(job)
    except Exception:
        traceback.print_exc()
        update(job_id, rewriting=False)


def recover() -> None:
    """Jobs interrupted by closing the app go back in the queue."""
    for job in reversed(all_jobs()):
        if job.get("status") == "cancelling":       # the app closed while it was stopping
            clean_partial(job)
            update(job["id"], status="cancelled", step=0, step_label="Cancelled", step_pct=None, drafts=[])
        elif job.get("status") in ("queued", "running"):
            update(job["id"], status="queued", step=0, step_label="Waiting")
            BACKEND.enqueue(job["id"])
        elif any(dr.get("music_busy") for dr in job.get("drafts") or []):   # app closed while mixing
            with _lock:
                j = load(job["id"])
                for dr in j.get("drafts") or []:
                    dr["music_busy"] = False
                save(j)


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
                                 dr.get("caption", ""), dr.get("kind") != "Long-form", float(dr.get("seconds") or 0),
                                 dr.get("description", ""), dr.get("hashtags", ""))
            set_post(job_id, draft_id, platform, status="done", url=res.get("url", ""), note=res.get("note", ""),
                     caption=res.get("caption", ""), at=time.time(), id=str(res.get("id") or ""))
            print(f"Posted {draft_id} to {platform}: {res.get('url') or res.get('note')}")
        except Exception as e:
            if not isinstance(e, social.SocialError):
                traceback.print_exc()
            msg = str(e) if isinstance(e, social.SocialError) else f"{type(e).__name__}: {e}"
            try:
                set_post(job_id, draft_id, platform, status="error", error=msg[:400])
            except Exception:
                traceback.print_exc()


# ---------- schedule: approved drafts wait for their platform's next slot ----------

def schedule_post(job: dict, dr: dict, platform: str, st: dict | None, now_: bool = False) -> dict:
    """What happens to one approved draft on one platform: posted now, given a slot, or (a promo teaser whose
    long-form isn't approved yet) left waiting. Caller holds _lock and saves the job."""
    st = st or {}
    now = time.time()
    after = now
    if dr.get("kind") == "Teaser" and not now_:
        lt = growth.long_time(job)
        if lt is None:
            return {"status": "waiting", "note": "Waits for the long-form video to be approved."}
        after = max(now, lt + growth.teaser_delay(st) + (30 * 60 if not growth.scheduled(st) else 0))
    if now_ or (not growth.scheduled(st) and after <= now + 60):
        return {"status": "queued", "slot": now}
    if not growth.scheduled(st):
        return {"status": "scheduled", "slot": after}
    taken = growth.taken_slots(all_jobs(), platform)
    learned = (_read(GROWTH_FILE).get("learned") or {})
    return {"status": "scheduled", "slot": growth.next_slot(st, platform, after, taken, learned)}


def scheduler() -> None:
    """Every 20 s: send posts whose slot has come; give waiting teasers a slot once their long-form has one.
    Only runs while the app is open; a slot missed while the computer was off posts as soon as it's back."""
    while True:
        time.sleep(20)
        try:
            due = []
            st = load_settings() or {}
            with _lock:
                for job in all_jobs():
                    changed = False
                    for dr in job.get("drafts") or []:
                        for platform, post in (dr.get("posts") or {}).items():
                            if post.get("status") == "waiting" and growth.long_time(job) is not None:
                                post.update(schedule_post(job, dr, platform, st))
                                changed = True
                            if post.get("status") == "scheduled" and float(post.get("slot") or 0) <= time.time():
                                post["status"] = "queued"
                                due.append((job["id"], dr["id"], platform))
                                changed = True
                    if changed:
                        save(job)
            for item in due:
                _posts.put(item)
        except Exception:
            traceback.print_exc()


# ---------- views: read them now and then, learn posting times, queue reposts of top performers ----------

STATS_EVERY = 3 * 3600      # how often each post's views are read
STATS_WINDOW = 60 * 86400   # posts older than this aren't read any more


def refresh_views() -> dict:
    now = time.time()
    errors = {}
    todo = []
    for job in all_jobs():
        for dr in job.get("drafts") or []:
            for platform, post in (dr.get("posts") or {}).items():
                if (post.get("status") == "done" and post.get("id") and platform != "tiktok"
                        and now - float(post.get("at") or 0) < STATS_WINDOW
                        and now - float(post.get("views_at") or 0) >= STATS_EVERY - 60):
                    todo.append((job["id"], dr["id"], platform, post["id"]))
    for job_id, draft_id, platform, pid in todo:
        if platform in errors:
            continue
        try:
            v = social.views(platform, pid)
            if v is not None:
                set_post(job_id, draft_id, platform, views=v, views_at=time.time(), views_error="")
        except KeyError:          # job deleted meanwhile
            pass
        except social.SocialError as e:
            errors[platform] = str(e)[:300]
        except Exception as e:
            errors[platform] = f"{type(e).__name__}: {e}"[:300]
    jobs = all_jobs()
    summary = {"checked": now, "errors": errors, "learned": growth.learn_times(jobs),
               "medians": growth.medians(jobs), "reposts": []}
    st = load_settings() or {}
    if st.get("repost"):
        connected = [k for k, v in social.status().items() if isinstance(v, dict) and v.get("connected")]
        for c in growth.repost_candidates(jobs, st, connected):
            rid = make_repost(c["job"], c["draft"], c["to"])
            if rid:
                summary["reposts"].append({**c, "id": rid})
    prev = _read(GROWTH_FILE)
    summary["repost_log"] = (prev.get("repost_log") or [])[-50:] + [dict(r, at=now) for r in summary["reposts"]]
    GROWTH_FILE.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def make_repost(job_id: str, draft_id: str, to: list[str]) -> str | None:
    """A copy of a top performer in the review queue, with fresh texts, aimed at `to`. Same video file."""
    with _lock:
        job = load(job_id)
        src = next((d for d in job.get("drafts") or [] if d["id"] == draft_id), None)
        if src is None or any(d.get("repost_of") == draft_id for d in job["drafts"]):
            return None
        new = {k: v for k, v in src.items() if k not in ("posts", "status", "priv", "fav", "copy_source")}
        new.update(id=f"r-{draft_id}", repost_of=draft_id, repost_to=to, created_at=time.time(), status="pending",
                   priv="", reason=f"Repost: did {_lift(job, src)} your usual views. Fresh title and caption.")
        job["drafts"].append(new)
        save(job)
    try:   # new texts, so the repost doesn't read like a duplicate
        copy = write_copy([new], LIBRARY / job_id)
        with _lock:
            job = load(job_id)
            for dr in job["drafts"]:
                if dr["id"] == new["id"] and not dr.get("posts"):
                    for k in ("title", "caption", "description", "hashtags", "copy_source"):
                        if k in new:
                            dr[k] = new[k]
            save(job)
        print(f"Repost of {draft_id} ready for review ({copy.get('source')})")
    except Exception:
        traceback.print_exc()
    return new["id"]


def _lift(job: dict, dr: dict) -> str:
    med = growth.medians(all_jobs())
    best = 0.0
    for platform, p in (dr.get("posts") or {}).items():
        if platform in med and isinstance(p.get("views"), (int, float)):
            best = max(best, p["views"] / max(med[platform]["median"], 1))
    return f"{best:.1f}x" if best else "better than"


def stats_loop() -> None:
    time.sleep(120)
    while True:
        try:
            refresh_views()
        except Exception:
            traceback.print_exc()
        time.sleep(STATS_EVERY)


def growth_status() -> dict:
    """For the Settings screen: learned times, medians, last check, and each platform's next free slot."""
    g = _read(GROWTH_FILE)
    st = load_settings() or {}
    jobs = all_jobs()
    nxt = {}
    if growth.scheduled(st):
        for p in growth.PLATFORMS:
            nxt[p] = growth.next_slot(st, p, time.time(), growth.taken_slots(jobs, p), g.get("learned") or {})
    queued = sum(1 for j in jobs for dr in j.get("drafts") or [] for x in (dr.get("posts") or {}).values()
                 if x.get("status") in ("scheduled", "waiting"))
    return {"checked": g.get("checked"), "errors": g.get("errors") or {}, "learned": g.get("learned") or {},
            "medians": g.get("medians") or {}, "reposts": (g.get("repost_log") or [])[-10:], "next": nxt,
            "scheduled": queued, "min_learn": growth.MIN_LEARN, "min_median": growth.MIN_MEDIAN}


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


# ---------- phone pairing ----------

_pair = {"code": "", "token": ""}
_bad_tries: list[float] = []


def load_pairing() -> None:
    try:
        _pair.update(json.loads(PAIR_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    env_code = os.environ.get("CREATOR_PAIR_CODE", "").strip()
    if env_code and env_code != _pair.get("code"):  # new code: old phones must pair again
        _pair.update(code=env_code, token="")
    if not (_pair.get("code") and _pair.get("token")):
        _pair.update(code=_pair.get("code") or f"{secrets.randbelow(1_000_000):06d}",
                     token=secrets.token_urlsafe(32))
        PAIR_FILE.write_text(json.dumps(_pair), encoding="utf-8")
        BACKEND.files_written()


def lan_addresses() -> list[str]:
    ips = set()
    try:  # the address this PC uses to reach the internet = its home-network address
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        ips.update(i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith(("127.", "169.254.")))


PAIR_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Pair your phone</title><link rel="icon" href="favicon-64.png">
<style>body{margin:0;font-family:Inter,system-ui,sans-serif;background:#050505;color:#F5F5F2;display:flex;justify-content:center}
main{max-width:420px;width:100%%;box-sizing:border-box;padding:56px 24px;display:flex;flex-direction:column;gap:16px}h1{margin:0;font-size:28px;letter-spacing:-.02em}
img{width:56px;height:auto}p{margin:0;color:#A3A3A3;line-height:1.5}input{font-size:28px;letter-spacing:.3em;text-align:center;padding:14px;width:100%%;box-sizing:border-box;
border:1px solid #2E2E2E;border-radius:12px;background:#0E0E0E;color:#F5F5F2}input:focus{outline:none;border-color:#D4FF3F}
button{font-size:17px;font-weight:700;padding:15px;border:0;border-radius:12px;background:#D4FF3F;color:#0A0A0A}.err{color:#FF8A80;font-weight:600}</style></head><body><main>
<img src="logo.svg" alt="">
<h1>Pair this phone</h1>
<p>Type your <b>pairing code</b>. %(hint)s You only do this once per phone.</p>%(err)s
<form method="post" action="pair"><input name="code" inputmode="numeric" autocomplete="one-time-code" maxlength="12"
required autofocus aria-label="Pairing code"><br><br><button style="width:100%%">Pair</button></form></main></body></html>"""


REMOTE_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Creator App</title>
<style>body{margin:0;font-family:Inter,system-ui,sans-serif;background:#050505;color:#F5F5F2;display:flex;justify-content:center}
main{max-width:420px;padding:56px 24px}p{color:#A3A3A3;line-height:1.5}</style></head><body><main>
<h1>Pair on home Wi-Fi first</h1><p>For safety, a phone can only be paired while it is on the same Wi-Fi as the computer.
Connect to your home Wi-Fi, open the Creator App phone app once, and it works from anywhere after that.</p></main></body></html>"""


def build_id() -> str:
    """Changes whenever the app page on this computer is updated, so open phones and browsers reload themselves."""
    try:
        st = (ROOT / "index.html").stat()
        return f"{st.st_mtime_ns:x}-{st.st_size:x}"
    except OSError:
        return ""


def load_settings() -> dict | None:
    """The Settings screen's choices, or None before they were first saved."""
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def save_settings(data) -> dict:
    if not isinstance(data, dict):
        raise ValueError("settings must be an object")
    LIBRARY.mkdir(exist_ok=True)
    tmp = SETTINGS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, SETTINGS_FILE)
    BACKEND.files_written()
    return data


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

    def is_local(self) -> bool:
        return not CLOUD and self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def paired(self) -> bool:
        if self.is_local():
            return True
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == "ca_token" and _pair["token"] and secrets.compare_digest(v, _pair["token"]):
                return True
        return False

    def guard(self, path: str) -> bool:
        """True if the request may go on; otherwise answers it (pairing page or 401)."""
        if path in OPEN_PATHS or self.paired():
            return True
        if path in ("/", "/index.html"):
            self.send_pair_page()
        else:
            self.fail(401, "This phone isn't paired with the computer yet. Close and reopen the app.")
        return False

    def send_pair_page(self, err=""):
        hint = "" if CLOUD else "It's shown in the black Creator App window on your computer."
        self.send_html(PAIR_PAGE % {"hint": hint, "err": f'<p class="err">{err}</p>' if err else ""})

    def send_html(self, html: str, status=200, headers=()):
        body = html.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def pair(self):
        n = min(int(self.headers.get("Content-Length") or 0), 1000)
        code = (parse_qs(self.rfile.read(n).decode(errors="replace")).get("code") or [""])[0].strip()
        now = time.time()
        _bad_tries[:] = [t for t in _bad_tries if now - t < 60]
        if len(_bad_tries) >= 5:
            return self.send_pair_page("Too many wrong codes. Wait a minute and try again.")
        if not secrets.compare_digest(code, _pair["code"]):
            _bad_tries.append(now)
            return self.send_pair_page("That code is not right.")
        print("A phone was paired with the app.")
        cookie = f"ca_token={_pair['token']}; Max-Age=315360000; Path=/; HttpOnly; SameSite=Lax"
        if CLOUD:
            cookie += "; Secure"
        self.send_response(303)
        self.send_header("Set-Cookie", cookie)
        self.send_header("Location", "./")
        self.send_header("Content-Length", "0")
        self.end_headers()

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
            if path == "/api/hello":  # lets the phone app find this computer on the home network
                return self.send_json({"app": "creator-app"})
            if not self.guard(path):
                return
            if path in STATIC:
                return self.send_file(ROOT / STATIC[path])
            if path == "/api/health":
                lan = self.is_local() and self.server.server_address[0] == "0.0.0.0"
                return self.send_json({"ok": True, "cloud": CLOUD,
                                      "pair_code": _pair["code"] if lan else "",
                                      "lan": [f"{ip}:{self.server.server_address[1]}" for ip in lan_addresses()] if lan else [],
                                      "claude_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
                                      "multi": MAX_FILES, "music": music_file().name if music_file() else "",
                                      "voice": load_voice(), "build": build_id()})
            if path == "/api/remote":   # the phone app learns the tunnel address and its key here (paired phones only)
                return self.send_json({"url": tunnel.public_url(), "token": _pair["token"]})
            if path == "/api/jobs":
                return self.send_json({"jobs": all_jobs()})
            if path == "/api/settings":
                return self.send_json({"settings": load_settings()})
            if path == "/api/music":
                st = music.status(MUSIC_LIB)
                st["mine"] = music_file().name if music_file() else ""
                return self.send_json(st)
            if path == "/api/growth":
                return self.send_json(growth_status())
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
                f = job_dir(m.group(1)) / name
                if not f.is_file():
                    BACKEND.file_missing(f)
                return self.send_file(f, download="download" in parse_qs(url.query))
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
        ctype = {".webmanifest": "application/manifest+json", ".js": "text/javascript", ".svg": "image/svg+xml"}.get(f.suffix) \
            or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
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
            # Prefix the upload folder name so downloads from different uploads don't overwrite each other.
            self.send_header("Content-Disposition", f'attachment; filename="{f.parent.name}-{f.name}"')
        self.end_headers()
        with BACKEND.using_files(), f.open("rb") as fh:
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
            if path == "/pair":
                return self.pair()
            if not self.guard(path):
                return
            if path == "/api/jobs":
                return self.upload()
            if path == "/api/uploads":  # start a piece-by-piece upload
                job = self.new_job(status="uploading")
                return job and self.send_json(job, 201)
            m = re.fullmatch(r"/api/uploads/([^/]+)/done", path)
            if m:
                job = load(m.group(1))
                if job.get("status") != "uploading":
                    return self.send_json(job)
                total = 0
                for s in sources(job):
                    f = LIBRARY / job["id"] / s["file"]
                    size = f.stat().st_size if f.exists() else 0
                    if s.get("size") and size != s["size"]:
                        return self.fail(400, f"upload of {s['name']} incomplete ({size} of {s['size']} bytes)")
                    total += size
                return self.finish_upload(job, total)
            m = re.fullmatch(r"/api/jobs/([^/]+)/drafts/([^/]+)", path)
            if m:
                return self.edit_draft(m.group(1), m.group(2))
            m = re.fullmatch(r"/api/jobs/([^/]+)/drafts/([^/]+)/music", path)
            if m:
                return self.set_music(m.group(1), m.group(2))
            if path == "/api/music/download":
                music.ensure_async(MUSIC_LIB)
                return self.send_json(music.status(MUSIC_LIB))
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
            if path == "/api/voice":
                body = self.read_json()
                VOICE_FILE.write_text(json.dumps({"about": str(body.get("about", ""))[:1000],
                                                  "tags": str(body.get("tags", ""))[:300]}), encoding="utf-8")
                return self.send_json(load_voice())
            m = re.fullmatch(r"/api/jobs/([^/]+)/copy", path)
            if m:
                job = update(m.group(1), rewriting=True)
                threading.Thread(target=rewrite_copy, args=(m.group(1),), daemon=True).start()
                return self.send_json(job)
            m = re.fullmatch(r"/api/jobs/([^/]+)/cancel", path)
            if m:
                return self.cancel_job(m.group(1))
            m = re.fullmatch(r"/api/jobs/([^/]+)/retry", path)
            if m:
                if load(m.group(1)).get("status") in ("queued", "running", "cancelling", "uploading"):
                    return self.fail(409, "already under way")
                cancel.forget(m.group(1))
                job = update(m.group(1), status="queued", step=0, step_label="Waiting", error="")
                BACKEND.enqueue(job["id"])
                return self.send_json(job)
            if path == "/api/settings":
                saved = save_settings(self.read_json())
                if saved.get("music") and saved.get("musicSource", "auto") != "mine":
                    music.ensure_async(MUSIC_LIB)
                return self.send_json({"settings": saved})
            if path == "/api/growth/refresh":     # read views now instead of waiting for the next check
                refresh_views()
                return self.send_json(growth_status())
            if path == "/api/key":
                key = str(self.read_json().get("key", "")).strip()
                KEY_FILE.write_text(key, encoding="utf-8")
                BACKEND.files_written()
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

    def do_PUT(self):
        path = urlparse(self.path).path
        try:
            if not self.guard(path):
                return
            m = re.fullmatch(r"/api/uploads/([^/]+)", path)
            if m:
                return self.upload_chunk(m.group(1))
            if path == "/api/music":
                return self.put_music()
            self.fail(404, "not found")
        except KeyError:
            self.fail(404, "not found")
        except ValueError as e:
            self.fail(400, str(e))

    def do_DELETE(self):
        if not self.guard(urlparse(self.path).path):
            return
        if urlparse(self.path).path == "/api/music":
            shutil.rmtree(MUSIC_DIR, ignore_errors=True)
            return self.send_json({"music": ""})
        m = re.fullmatch(r"/api/jobs/([^/]+)/drafts/([^/]+)", urlparse(self.path).path)
        if m:
            return self.delete_draft(m.group(1), m.group(2))
        m = re.fullmatch(r"/api/jobs/([^/]+)", urlparse(self.path).path)
        try:
            if not m:
                return self.fail(404, "not found")
            job_dir(m.group(1))
            if load(m.group(1)).get("status") in ("running", "cancelling"):
                return self.fail(409, "still processing")
            BACKEND.delete(m.group(1))
            BACKEND.files_written()
            self.send_json({"ok": True})
        except KeyError:
            self.fail(404, "not found")

    def cancel_job(self, job_id: str):
        """Stop a cut. Running: kill its ffmpegs now; the worker winds down, cleans up and marks it cancelled (the
        job shows "cancelling" until then, usually a second or two; up to a minute if a Claude answer is on its way).
        Waiting: marked cancelled straight away. Still uploading: the upload is dropped and the job deleted."""
        with _lock:
            job = load(job_id)
            st = job.get("status")
            if st == "uploading":
                for _ in range(6):   # Windows: the piece being written may hold its file for a moment
                    try:
                        BACKEND.delete(job_id)
                        break
                    except FileNotFoundError:
                        break
                    except OSError:
                        time.sleep(0.5)
                BACKEND.files_written()
                return self.send_json({"id": job_id, "status": "deleted"})
            if st not in ("queued", "running"):
                return self.send_json(job)    # finished or already stopped; nothing to do
            running = cancel.request(job_id)
            if running or st == "running":
                job.update(status="cancelling", step_label="Cancelling")
            else:
                job.update(status="cancelled", step=0, step_label="Cancelled", step_pct=None, cancelled=time.time())
            save(job)
        return self.send_json(job)

    def delete_draft(self, job_id: str, draft_id: str):
        """Removes one draft and its video file from this computer. Posts already on a platform stay there."""
        try:
            job_dir(job_id)
            job = load(job_id)
        except KeyError:
            return self.fail(404, "not found")
        drafts = job.get("drafts") or []
        dr = next((x for x in drafts if x.get("id") == draft_id), None)
        if dr is None:
            return self.fail(404, "not found")
        if any(p.get("status") in ("queued", "posting") for p in (dr.get("posts") or {}).values()):
            return self.fail(409, "This video is uploading to a platform right now. Try again when that's done.")
        name = str(dr.get("file") or "")
        shared = any(x is not dr and x.get("file") == name for x in drafts)   # a repost uses the same video
        if SAFE_NAME.match(name) and not shared:
            for f in (LIBRARY / job_id / name, (LIBRARY / job_id / name).with_suffix(".ass")):
                with contextlib.suppress(OSError):
                    f.unlink()
        with _lock:  # re-read, so an edit saved meanwhile isn't lost
            job = load(job_id)
            job["drafts"] = [x for x in job.get("drafts") or [] if x.get("id") != draft_id]
            save(job)
        BACKEND.files_written()
        return self.send_json(job)

    def upload(self):
        """Whole file in one request (older app pages)."""
        job = self.new_job()
        if not job:
            return
        size = int(self.headers.get("Content-Length") or 0)
        if size <= 0:
            BACKEND.delete(job["id"])
            return self.fail(411, "empty upload")
        if len(sources(job)) > 1:
            BACKEND.delete(job["id"])
            return self.fail(400, "send several videos piece by piece (api/uploads)")
        if not self.receive(LIBRARY / job["id"] / job["source"], 0, size):
            shutil.rmtree(LIBRARY / job["id"], ignore_errors=True)
            return self.fail(400, "upload was cut off")
        self.finish_upload(job, size)

    def new_job(self, status="queued") -> dict | None:
        # Several videos in one job: X-Files lists them ([{"name", "size"}, ...]); pieces then say ?part=N.
        try:
            files = json.loads(unquote(self.headers.get("X-Files") or "null"))
            files = [{"name": Path(str(f["name"])).name, "size": int(f.get("size") or 0)} for f in files] if files else None
        except (TypeError, ValueError, KeyError):
            self.fail(400, "bad file list")
            return None
        if files is None:
            files = [{"name": Path(unquote(self.headers.get("X-Filename") or "upload.mp4")).name,
                      "size": int(self.headers.get("X-Size") or 0)}]
        if len(files) > MAX_FILES:
            self.fail(400, f"Up to {MAX_FILES} videos at once, please.")
            return None
        for f in files:
            ext = Path(f["name"]).suffix.lower()
            if ext not in VIDEO_EXT and ext not in IMAGE_EXT:
                self.fail(400, f"{f['name']} is not a video or photo I can read ({ext or 'no extension'}). "
                               "Use MP4 or MOV for videos, JPG or PNG for photos.")
                return None
        pics = sum(Path(f["name"]).suffix.lower() in IMAGE_EXT for f in files)
        if pics == len(files):
            self.fail(400, "Add at least one video. Photos go into the videos made from it.")
            return None
        vids = len(files) - pics
        name = files[0]["name"] if len(files) == 1 else (
            f"{vids} video{'s' if vids != 1 else ''}" + (f" + {pics} photo{'s' if pics != 1 else ''}" if pics else ""))
        try:
            opts = options_from(json.loads(unquote(self.headers.get("X-Options") or "{}")))
        except (TypeError, ValueError) as e:
            self.fail(400, f"bad options: {e}")
            return None
        job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        (LIBRARY / job_id).mkdir(parents=True)
        if len(files) == 1:
            srcs = [dict(files[0], file="source" + Path(files[0]["name"]).suffix.lower())]
        else:
            srcs = [dict(f, file=f"source_{i:02d}{Path(f['name']).suffix.lower()}") for i, f in enumerate(files, 1)]
        job = {"id": job_id, "name": name, "size": sum(f["size"] for f in files), "created": time.time(),
               "source": srcs[0]["file"], "options": opts.__dict__, "status": status, "step": 0,
               "step_label": "Uploading" if status == "uploading" else "Waiting", "error": "", "drafts": []}
        if len(srcs) > 1:
            job["sources"] = srcs
        for s in srcs:
            (LIBRARY / job_id / s["file"]).touch()
        with _lock:
            save(job)
        return job

    def receive(self, f: Path, offset: int, n: int) -> bool:
        """Write the request body (n bytes) into f at offset. False if the connection dropped."""
        with BACKEND.using_files(), f.open("r+b" if f.exists() else "wb") as fh:
            fh.seek(offset)
            fh.truncate()
            left = n
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                fh.write(chunk)
                left -= len(chunk)
        return left == 0

    def finish_upload(self, job: dict, size: int):
        job = update(job["id"], size=size, status="queued", step=0, step_label="Waiting")
        BACKEND.files_written()
        BACKEND.enqueue(job["id"])
        self.send_json(job, 201)

    def upload_chunk(self, job_id: str):
        """PUT /api/uploads/<id>?offset=N: one piece of a big upload. Pieces survive a flaky phone connection:
        the app re-sends a piece that failed, from the size this answer reports."""
        job = load(job_id)
        if job.get("status") != "uploading":
            return self.fail(409, "upload already finished")
        q = parse_qs(urlparse(self.path).query)
        part = int((q.get("part") or ["0"])[0])
        srcs = sources(job)
        if not 0 <= part < len(srcs):
            return self.fail(400, "no such part")
        f = LIBRARY / job_id / srcs[part]["file"]
        have = f.stat().st_size if f.exists() else 0
        offset = int((q.get("offset") or ["0"])[0])
        n = int(self.headers.get("Content-Length") or 0)
        if offset > have or n <= 0 or n > 64 << 20:
            return self.send_json({"error": "bad piece", "size": have}, 409)
        ok = self.receive(f, offset, n)
        self.send_json({"size": f.stat().st_size} if ok else {"error": "piece was cut off", "size": offset},
                       200 if ok else 400)

    def put_music(self):
        """PUT /api/music (whole file, X-Filename): the one music track. Replaces the old one."""
        name = Path(unquote(self.headers.get("X-Filename") or "")).name
        ext = Path(name).suffix.lower()
        if ext not in {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".flac"}:
            return self.fail(400, "Pick an MP3, M4A, WAV, OGG or FLAC file.")
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 200 << 20:
            return self.fail(400, "Music file must be under 200 MB.")
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name).stem)[:60] or "music"
        tmp = LIBRARY / "music.part"
        if not self.receive(tmp, 0, n):
            tmp.unlink(missing_ok=True)
            return self.fail(400, "upload was cut off")
        shutil.rmtree(MUSIC_DIR, ignore_errors=True)
        MUSIC_DIR.mkdir(parents=True)
        os.replace(tmp, MUSIC_DIR / (safe + ext))
        BACKEND.files_written()
        self.send_json({"music": safe + ext})

    def publish(self, job_id, draft_id):
        body = self.read_json()
        wanted = body.get("platforms") or []
        now_ = bool(body.get("now"))
        st = social.status()
        prefs = load_settings() or {}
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
                posts[p] = schedule_post(job, dr, p, prefs, now_)
                if posts[p]["status"] == "queued":
                    queued.append(p)
            save(job)
        for p in queued:
            _posts.put((job_id, draft_id, p))
        self.send_json(dr)

    def set_music(self, job_id, draft_id):
        body = self.read_json()
        choice = str(body.get("track", "same"))
        volume = body.get("volume")
        with _lock:
            job = load(job_id)
            dr = next((d for d in job["drafts"] if d["id"] == draft_id), None)
            if dr is None:
                return self.fail(404, "no such draft")
            if any((p or {}).get("status") in ("posting", "done") for p in (dr.get("posts") or {}).values()):
                return self.fail(409, "This video is already posted, so its music can't change any more.")
            if any(x is not dr and x.get("file") == dr.get("file") for x in job["drafts"]):
                return self.fail(409, "A repost shares this video, so its music stays as it was.")
            if dr.get("music_busy"):
                return self.fail(409, "Still mixing the last change.")
            dr.update(music_busy=True, music_note="")
            save(job)
        threading.Thread(target=change_music, args=(job_id, draft_id, choice, volume), daemon=True).start()
        self.send_json(job)

    def edit_draft(self, job_id, draft_id):
        patch = {k: v for k, v in self.read_json().items() if k in DRAFT_FIELDS and isinstance(v, str)}
        with _lock:
            job = load(job_id)
            for dr in job["drafts"]:
                if dr["id"] == draft_id:
                    dr.update(patch)
                    if patch.get("status") and patch["status"] != "approved":   # back to waiting: drop its slots
                        dr["posts"] = {k: v for k, v in (dr.get("posts") or {}).items()
                                       if v.get("status") not in ("scheduled", "waiting")}
                    save(job)
                    return self.send_json(dr)
        self.fail(404, "no such draft")


class RemoteHandler(Handler):
    """Requests from the internet, passed on by the Cloudflare tunnel. Only phones already paired on home Wi-Fi get in."""

    def is_local(self) -> bool:
        return False

    def send_pair_page(self, err=""):
        self.send_html(REMOTE_PAGE, 401)

    def pair(self):
        n = min(int(self.headers.get("Content-Length") or 0), 1000)
        self.rfile.read(n)
        return self.send_pair_page()

    def too_big(self) -> bool:
        if int(self.headers.get("Content-Length") or 0) <= REMOTE_MAX_BODY:
            return False
        self.close_connection = True
        self.fail(413, "Too big to send over the internet in one piece. Update the app on the computer and try again.")
        return True

    def do_POST(self):
        if not self.too_big():
            super().do_POST()

    def do_PUT(self):
        if not self.too_big():
            super().do_PUT()


def serve_remote() -> None:
    """Start the tunnel's entrance (this computer only) and, if it was set up, the tunnel itself."""
    try:
        remote = Server(("127.0.0.1", REMOTE_PORT), RemoteHandler)
    except OSError:
        print(f"Port {REMOTE_PORT} is busy, so the phone app can't reach this computer from outside home right now.")
        return
    threading.Thread(target=remote.serve_forever, daemon=True).start()
    if tunnel.start(REMOTE_PORT):
        print(f"  From anywhere: the phone app uses {tunnel.public_url()} when it's not on your home Wi-Fi.\n")


def serve(host: str, port: int) -> Server:
    """Set up storage, pairing and the worker, and return the web server (not yet serving)."""
    LIBRARY.mkdir(parents=True, exist_ok=True)
    load_key()
    load_pairing()
    BACKEND.start()
    recover_posts()
    threading.Thread(target=poster, daemon=True).start()
    threading.Thread(target=scheduler, daemon=True).start()
    threading.Thread(target=stats_loop, daemon=True).start()
    st = load_settings() or {}
    if st.get("music") and st.get("musicSource", "auto") != "mine":
        music.ensure_async(MUSIC_LIB)          # fetch the free library once, before the first job needs it
    return Server((host, port), Handler)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--lan", action="store_true", help="also accept phones on the home network (they must pair)")
    args = p.parse_args()
    global PORT
    PORT = args.port

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("ffmpeg is not installed or not on PATH. On Windows: winget install Gyan.FFmpeg, "
                         "then close this window and start the app again.")
    try:
        httpd = serve("0.0.0.0" if args.lan else "127.0.0.1", args.port)
    except OSError:
        raise SystemExit(f"Port {args.port} is busy: the app is probably already running in another window. "
                         "Close that window and start the app again.")
    url = f"http://localhost:{args.port}/"
    print(f"Creator App is running at {url}  (keep this window open; close it to stop the app)")
    if args.lan:
        where = ", ".join(f"{ip}:{args.port}" for ip in lan_addresses()) or "(no home network found)"
        print(f"\n  Phones on your Wi-Fi: open http://{where.split(',')[0]}  pairing code  {_pair['code']}\n"
              "  If Windows asks whether to allow Python on networks, tick both boxes and click Allow.\n")
    serve_remote()
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
