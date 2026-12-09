"""Real posting to YouTube, Facebook Pages, Instagram and TikTok, from this computer.

Each platform needs a developer app that you create once (see SOCIAL_SETUP.md). Its keys and the sign-in tokens
are stored in social.json next to the app (never committed, never sent anywhere but the platform itself).

Accounts are connected through the platform's own sign-in page, which sends the browser back to
http://127.0.0.1:8765/oauth/youtube/callback (YouTube) or http://localhost:8765/oauth/<platform>/callback
(Facebook, Instagram, TikTok). So connecting has to happen in a browser on this computer.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .describe import compose

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "social.json"
GRAPH = "v26.0"
PLATFORMS = ("youtube", "facebook", "instagram", "tiktok")
TIKTOK = "https://open.tiktokapis.com/v2"
USER_AGENT = "CreatorApp/0.2 (local)"

_lock = threading.Lock()
_states: dict[str, tuple[str, float, str]] = {}   # oauth state -> (platform, created, pkce verifier)


class SocialError(RuntimeError):
    pass


# ---------- storage ----------

def _load() -> dict:
    try:
        return json.loads(STORE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(data: dict) -> None:
    tmp = STORE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, STORE)


def _get(section: str) -> dict:
    return dict(_load().get(section) or {})


def _put(section: str, **patch) -> None:
    with _lock:
        data = _load()
        cur = dict(data.get(section) or {})
        for k, v in patch.items():
            if v is None:
                cur.pop(k, None)
            else:
                cur[k] = v
        data[section] = cur
        _save(data)


def keys_section(platform: str) -> str:
    """Facebook and Instagram share one Meta developer app."""
    return "meta" if platform in ("facebook", "instagram") else platform


def status() -> dict:
    """What the browser may see: which keys are saved and who is connected. Never secrets."""
    data = _load()
    out = {}
    for p in PLATFORMS:
        k = data.get(keys_section(p)) or {}
        acct = data.get(p) or {}
        out[p] = {
            "has_keys": bool(k.get("client_id") and k.get("client_secret")),
            "client_id": k.get("client_id", ""),
            "connected": bool(acct.get("name")),
            "account": acct.get("name", ""),
            "choices": [c["name"] for c in acct.get("choices", [])],
        }
    out["youtube_privacy"] = (data.get("prefs") or {}).get("youtube_privacy", "public")
    return out


def save_keys(section: str, client_id: str, client_secret: str) -> None:
    if section not in ("youtube", "meta", "tiktok"):
        raise ValueError("unknown platform")
    client_id, client_secret = client_id.strip(), client_secret.strip()
    cur = _get(section)
    if client_secret == "" and client_id and cur.get("client_secret"):
        client_secret = cur["client_secret"]          # only the ID changed; keep the saved secret
    _put(section, client_id=client_id or None, client_secret=client_secret or None)


def save_prefs(**prefs) -> None:
    if "youtube_privacy" in prefs and prefs["youtube_privacy"] not in ("public", "unlisted", "private"):
        raise ValueError("bad privacy")
    _put("prefs", **prefs)


def disconnect(platform: str) -> None:
    with _lock:
        data = _load()
        data.pop(platform, None)
        _save(data)


def choose_account(platform: str, index: int) -> None:
    acct = _get(platform)
    choices = acct.get("choices") or []
    if not 0 <= index < len(choices):
        raise ValueError("no such account")
    _put(platform, **choices[index], choices=choices)


# ---------- HTTP ----------

def _req(method: str, url: str, *, params=None, form=None, json_body=None, headers=None, body=None, length=None,
         timeout=60):
    """One HTTP call. Returns the parsed JSON (or {} for an empty body) and the response headers."""
    if params:
        url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
    h = {"User-Agent": USER_AGENT}
    h.update(headers or {})
    data = body
    if form is not None:
        data = urllib.parse.urlencode(form).encode()
        h["Content-Type"] = "application/x-www-form-urlencoded"
    elif json_body is not None:
        data = json.dumps(json_body).encode()
        h["Content-Type"] = "application/json; charset=UTF-8"
    if length is not None:
        h["Content-Length"] = str(length)
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            hdrs = dict(r.headers)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            err = json.loads(raw)
        except ValueError:
            err = {}
        raise SocialError(_error_text(err) or f"HTTP {e.code} from {urllib.parse.urlparse(url).netloc}") from None
    except urllib.error.URLError as e:
        raise SocialError(f"Could not reach {urllib.parse.urlparse(url).netloc}: {e.reason}") from None
    try:
        return (json.loads(raw) if raw.strip() else {}), hdrs
    except ValueError:
        return {"_text": raw.decode("utf-8", "replace")}, hdrs


def _error_text(err) -> str:
    e = err.get("error") if isinstance(err, dict) else None
    if isinstance(e, dict):
        msg = e.get("error_user_msg") or e.get("message") or ""
        if e.get("errors") and isinstance(e["errors"], list) and e["errors"][0].get("reason"):
            msg += f" ({e['errors'][0]['reason']})"
        return msg.strip()
    if isinstance(e, str):
        return (err.get("error_description") or e).strip()
    return ""


# ---------- sign-in (OAuth) ----------

def redirect_uri(platform: str, port: int) -> str:
    host = "127.0.0.1" if platform == "youtube" else "localhost"
    return f"http://{host}:{port}/oauth/{platform}/callback"


def auth_url(platform: str, port: int) -> str:
    keys = _get(keys_section(platform))
    if not keys.get("client_id"):
        raise SocialError("Add the developer keys in Settings first.")
    state = secrets.token_urlsafe(24)
    now = time.time()
    for s, v in list(_states.items()):
        if now - v[1] > 900:
            _states.pop(s, None)
    verifier = secrets.token_urlsafe(48)
    _states[state] = (platform, now, verifier)
    if platform == "youtube":
        q = {"client_id": keys["client_id"], "redirect_uri": redirect_uri(platform, port), "response_type": "code",
             "scope": "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly",
             "access_type": "offline", "prompt": "consent", "state": state}
        return "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(q)
    if platform == "tiktok":
        q = {"client_key": keys["client_id"], "response_type": "code", "scope": "user.info.basic,video.upload",
             "redirect_uri": redirect_uri(platform, port), "state": state,
             "code_challenge": hashlib.sha256(verifier.encode()).hexdigest(), "code_challenge_method": "S256"}
        return "https://www.tiktok.com/v2/auth/authorize/?" + urllib.parse.urlencode(q)
    scopes = ["pages_show_list", "pages_read_engagement", "pages_manage_posts", "business_management"]
    if platform == "instagram":
        scopes += ["instagram_basic", "instagram_content_publish", "instagram_manage_insights"]
    q = {"client_id": keys["client_id"], "redirect_uri": redirect_uri(platform, port), "state": state,
         "response_type": "code", "scope": ",".join(scopes)}
    return f"https://www.facebook.com/{GRAPH}/dialog/oauth?" + urllib.parse.urlencode(q)


def finish_auth(platform: str, query: dict, port: int) -> str:
    """Handle the platform sending the browser back. Returns the connected account's name."""
    state = query.get("state", "")
    saved = _states.pop(state, None)
    if not saved or saved[0] != platform:
        raise SocialError("This sign-in link expired. Press Connect again.")
    if query.get("error"):
        raise SocialError(query.get("error_description") or query.get("error_message") or query["error"])
    code = query.get("code")
    if not code:
        raise SocialError("The platform did not send a sign-in code back.")
    keys = _get(keys_section(platform))
    if platform == "youtube":
        return _finish_youtube(keys, code, port)
    if platform == "tiktok":
        return _finish_tiktok(keys, code, port, saved[2])
    return _finish_meta(platform, keys, code, port)


def _finish_youtube(keys, code, port) -> str:
    tok, _ = _req("POST", "https://oauth2.googleapis.com/token", form={
        "code": code, "client_id": keys["client_id"], "client_secret": keys["client_secret"],
        "redirect_uri": redirect_uri("youtube", port), "grant_type": "authorization_code"})
    if not tok.get("refresh_token"):
        raise SocialError("Google did not give a lasting sign-in. Remove the app's access at "
                          "myaccount.google.com/permissions, then press Connect again.")
    access = tok["access_token"]
    ch, _ = _req("GET", "https://www.googleapis.com/youtube/v3/channels", params={"part": "snippet", "mine": "true"},
                 headers={"Authorization": f"Bearer {access}"})
    items = ch.get("items") or []
    if not items:
        raise SocialError("This Google account has no YouTube channel yet. Create one on youtube.com first.")
    name = items[0]["snippet"]["title"]
    _put("youtube", name=name, channel_id=items[0]["id"], refresh_token=tok["refresh_token"], access_token=access,
         expires=time.time() + int(tok.get("expires_in", 3600)) - 60)
    return name


def _finish_meta(platform, keys, code, port) -> str:
    g = f"https://graph.facebook.com/{GRAPH}"
    short, _ = _req("GET", f"{g}/oauth/access_token", params={
        "client_id": keys["client_id"], "client_secret": keys["client_secret"],
        "redirect_uri": redirect_uri(platform, port), "code": code})
    long_, _ = _req("GET", f"{g}/oauth/access_token", params={
        "grant_type": "fb_exchange_token", "client_id": keys["client_id"], "client_secret": keys["client_secret"],
        "fb_exchange_token": short["access_token"]})
    user_token = long_["access_token"]
    pages, _ = _req("GET", f"{g}/me/accounts", params={
        "fields": "id,name,access_token,instagram_business_account{id,username}", "limit": 100,
        "access_token": user_token})
    pages = pages.get("data") or []
    if platform == "facebook":
        choices = [{"name": p["name"], "page_id": p["id"], "page_token": p["access_token"], "user_token": user_token}
                   for p in pages]
        if not choices:
            raise SocialError("No Facebook Page found. Apps can only post to Pages you manage, not personal "
                              "profiles. If you have a Page, press Connect again and tick it in the Facebook window.")
    else:
        choices = [{"name": "@" + p["instagram_business_account"].get("username", "?"),
                    "ig_id": p["instagram_business_account"]["id"], "page_token": p["access_token"]}
                   for p in pages if p.get("instagram_business_account")]
        if not choices:
            raise SocialError("No Instagram professional account found. Switch Instagram to a Creator or Business "
                              "account, link it to a Facebook Page, then press Connect again and tick both.")
    _put(platform, **choices[0], choices=choices)
    return choices[0]["name"]


def _tiktok_tokens(tok: dict) -> dict:
    if not tok.get("access_token"):
        raise SocialError(_error_text(tok) or "TikTok did not return a sign-in token.")
    return {"access_token": tok["access_token"], "refresh_token": tok.get("refresh_token", ""),
            "expires": time.time() + int(tok.get("expires_in", 86400)) - 60}


def _finish_tiktok(keys, code, port, verifier) -> str:
    tok, _ = _req("POST", f"{TIKTOK}/oauth/token/", form={
        "client_key": keys["client_id"], "client_secret": keys["client_secret"], "code": code,
        "grant_type": "authorization_code", "redirect_uri": redirect_uri("tiktok", port), "code_verifier": verifier})
    t = _tiktok_tokens(tok)
    info, _ = _req("GET", f"{TIKTOK}/user/info/", params={"fields": "display_name"},
                   headers={"Authorization": f"Bearer {t['access_token']}"})
    name = ((info.get("data") or {}).get("user") or {}).get("display_name") or "TikTok account"
    _put("tiktok", name=name, **t)
    return name


def _tiktok_token() -> str:
    acct, keys = _get("tiktok"), _get("tiktok")
    if not acct.get("refresh_token"):
        raise SocialError("TikTok is not connected.")
    if acct.get("expires", 0) > time.time():
        return acct["access_token"]
    try:
        tok, _ = _req("POST", f"{TIKTOK}/oauth/token/", form={
            "client_key": keys.get("client_id", ""), "client_secret": keys.get("client_secret", ""),
            "grant_type": "refresh_token", "refresh_token": acct["refresh_token"]})
        t = _tiktok_tokens(tok)
    except SocialError as e:
        raise SocialError(f"TikTok sign-in expired ({e}). Disconnect and connect TikTok again.") from None
    _put("tiktok", **t)
    return t["access_token"]


def _youtube_token() -> str:
    acct = _get("youtube")
    keys = _get(keys_section("youtube"))
    if not acct.get("refresh_token"):
        raise SocialError("YouTube is not connected.")
    if acct.get("access_token") and acct.get("expires", 0) > time.time():
        return acct["access_token"]
    try:
        tok, _ = _req("POST", "https://oauth2.googleapis.com/token", form={
            "client_id": keys.get("client_id", ""), "client_secret": keys.get("client_secret", ""),
            "refresh_token": acct["refresh_token"], "grant_type": "refresh_token"})
    except SocialError as e:
        raise SocialError(f"YouTube sign-in expired ({e}). Disconnect and connect YouTube again.") from None
    _put("youtube", access_token=tok["access_token"], expires=time.time() + int(tok.get("expires_in", 3600)) - 60)
    return tok["access_token"]


# ---------- publishing ----------

def publish(platform: str, video: Path, title: str, caption: str, short: bool, seconds: float,
            description: str = "", hashtags: str = "") -> dict:
    """Upload one video. Returns {"url": ..., "note": ...}. Raises SocialError with a readable message.
    The text each platform gets (title, caption/description and hashtags within its limits) comes from compose()."""
    if not video.is_file():
        raise SocialError("The video file is missing from the library folder.")
    if platform not in PLATFORMS:
        raise SocialError(f"Posting to {platform} is not supported yet.")
    c = compose(platform, title, caption, description, hashtags, short)
    if platform == "youtube":
        return _publish_youtube(video, c["title"], c["text"], short)
    if platform == "facebook":
        return _publish_facebook(video, c["title"], c["text"], short, seconds)
    if platform == "instagram":
        return _publish_instagram(video, c["title"], c["text"], seconds)
    res = _publish_tiktok(video)
    res["caption"] = c["text"]          # TikTok's inbox upload can't carry text; the app shows it to copy
    return res


# ---------- views (for reposting top performers and learning posting times) ----------

def views(platform: str, post_id: str) -> int | None:
    """How often a post was watched so far, or None where the platform doesn't tell this app (TikTok inbox uploads
    have no post ID). Raises SocialError with a readable message (e.g. a connection that needs renewing)."""
    if not post_id:
        return None
    if platform == "youtube":
        res, _ = _req("GET", "https://www.googleapis.com/youtube/v3/videos",
                      params={"part": "statistics", "id": post_id},
                      headers={"Authorization": f"Bearer {_youtube_token()}"})
        items = res.get("items") or []
        return int((items[0].get("statistics") or {}).get("viewCount", 0)) if items else None
    g = f"https://graph.facebook.com/{GRAPH}"
    if platform == "instagram":
        acct = _get("instagram")
        if not acct.get("page_token"):
            raise SocialError("Instagram is not connected.")
        try:
            res, _ = _req("GET", f"{g}/{post_id}/insights", params={"metric": "views"},
                          headers={"Authorization": f"OAuth {acct['page_token']}"})
        except SocialError as e:
            raise SocialError(f"Instagram didn't share views ({e}). Connect Instagram again so the app may read "
                              "insights.") from None
        return _metric(res, ("views",))
    if platform == "facebook":
        acct = _get("facebook")
        if not acct.get("page_token"):
            raise SocialError("Facebook is not connected.")
        res, _ = _req("GET", f"{g}/{post_id}/video_insights", headers={"Authorization": f"OAuth {acct['page_token']}"})
        # Reels report plays, Page videos report views.
        return _metric(res, ("blue_reels_play_count", "fb_reels_total_plays", "total_video_views"))
    return None


def _metric(res: dict, names: tuple[str, ...]) -> int | None:
    found = {}
    for row in res.get("data") or []:
        vals = row.get("values") or []
        v = vals[-1].get("value") if vals else row.get("total_value", {}).get("value")
        if isinstance(v, (int, float)):
            found[row.get("name")] = int(v)
    for n in names:
        if n in found:
            return found[n]
    return None


def _clean_title(title: str) -> str:
    t = " ".join((title or "").replace("<", "").replace(">", "").split())
    return (t or "Untitled")[:100]


def _publish_youtube(video: Path, title: str, caption: str, short: bool) -> dict:
    token = _youtube_token()
    privacy = (_get("prefs").get("youtube_privacy") or "public")
    meta = {"snippet": {"title": _clean_title(title), "description": caption, "categoryId": "22"},
            "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False}}
    size = video.stat().st_size
    _, hdrs = _req("POST", "https://www.googleapis.com/upload/youtube/v3/videos",
                   params={"uploadType": "resumable", "part": "snippet,status"}, json_body=meta,
                   headers={"Authorization": f"Bearer {token}", "X-Upload-Content-Length": str(size),
                            "X-Upload-Content-Type": "video/mp4"})
    loc = hdrs.get("Location") or hdrs.get("location")
    if not loc:
        raise SocialError("YouTube did not start the upload.")
    with video.open("rb") as fh:
        res, _ = _req("PUT", loc, body=fh, length=size, headers={"Content-Type": "video/mp4"}, timeout=1800)
    vid = res.get("id")
    if not vid:
        raise SocialError("YouTube accepted the upload but sent no video ID back.")
    got = (res.get("status") or {}).get("privacyStatus", privacy)
    note = ""
    if got == "private" and privacy != "private":
        note = ("YouTube kept it private. Uploads from a new, unaudited Google developer project stay private "
                "until Google's audit passes (see SOCIAL_SETUP.md).")
    url = f"https://youtube.com/shorts/{vid}" if short else f"https://youtu.be/{vid}"
    return {"url": url, "note": note, "id": vid}


def _publish_facebook(video: Path, title: str, caption: str, short: bool, seconds: float) -> dict:
    acct = _get("facebook")
    if not acct.get("page_token"):
        raise SocialError("Facebook is not connected.")
    page, ptok = acct["page_id"], acct["page_token"]
    g = f"https://graph.facebook.com/{GRAPH}"
    size = video.stat().st_size
    text = (caption or "").strip()
    if short and 3 <= seconds <= 90:
        start, _ = _req("POST", f"{g}/{page}/video_reels", json_body={"upload_phase": "start", "access_token": ptok})
        vid = start["video_id"]
        with video.open("rb") as fh:
            _req("POST", f"https://rupload.facebook.com/video-upload/{GRAPH}/{vid}", body=fh, length=size,
                 headers={"Authorization": f"OAuth {ptok}", "offset": "0", "file_size": str(size),
                          "Content-Type": "application/octet-stream"}, timeout=1800)
        _req("POST", f"{g}/{page}/video_reels", form={
            "access_token": ptok, "video_id": vid, "upload_phase": "finish", "video_state": "PUBLISHED",
            "description": text})
        return {"url": f"https://www.facebook.com/reel/{vid}", "note": "", "id": vid}
    # Long-form (or a short outside the Reels 3-90 s window): normal Page video via an upload session.
    keys, utok = _get("meta"), acct.get("user_token", "")
    sess, _ = _req("POST", f"{g}/{keys['client_id']}/uploads", params={
        "file_name": video.name, "file_length": size, "file_type": "video/mp4", "access_token": utok})
    with video.open("rb") as fh:
        up, _ = _req("POST", f"{g}/{sess['id']}", body=fh, length=size, timeout=3600,
                     headers={"Authorization": f"OAuth {utok}", "file_offset": "0",
                              "Content-Type": "application/octet-stream"})
    res, _ = _req("POST", f"https://graph-video.facebook.com/{GRAPH}/{page}/videos", form={
        "access_token": ptok, "title": _clean_title(title), "description": text,
        "fbuploader_video_file_chunk": up["h"]}, timeout=600)
    vid = res.get("id", "")
    return {"url": f"https://www.facebook.com/{page}/videos/{vid}", "note": "", "id": vid}


def _publish_instagram(video: Path, title: str, caption: str, seconds: float) -> dict:
    acct = _get("instagram")
    if not acct.get("ig_id"):
        raise SocialError("Instagram is not connected.")
    if seconds > 15 * 60:
        raise SocialError("Instagram Reels can be at most 15 minutes long.")
    ig, tok = acct["ig_id"], acct["page_token"]
    g = f"https://graph.facebook.com/{GRAPH}"
    size = video.stat().st_size
    text = (caption or "").strip() or (title or "").strip()
    cont, _ = _req("POST", f"{g}/{ig}/media", params={"upload_type": "resumable"}, json_body={
        "media_type": "REELS", "caption": text[:2200], "share_to_feed": True, "upload_type": "resumable"},
        headers={"Authorization": f"Bearer {tok}"})
    cid = cont["id"]
    with video.open("rb") as fh:
        _req("POST", f"https://rupload.facebook.com/ig-api-upload/{GRAPH}/{cid}", body=fh, length=size,
             headers={"Authorization": f"OAuth {tok}", "offset": "0", "file_size": str(size),
                      "Content-Type": "application/octet-stream"}, timeout=1800)
    deadline = time.time() + 15 * 60
    while True:  # Instagram processes the video before it can be published
        st, _ = _req("GET", f"{g}/{cid}", params={"fields": "status_code,status"},
                     headers={"Authorization": f"OAuth {tok}"})
        code = st.get("status_code")
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise SocialError("Instagram could not process the video: " + str(st.get("status") or code))
        if time.time() > deadline:
            raise SocialError("Instagram took longer than 15 minutes to process the video.")
        time.sleep(_SLEEP)
    pub, _ = _req("POST", f"{g}/{ig}/media_publish", params={"creation_id": cid},
                  headers={"Authorization": f"OAuth {tok}"})
    mid = pub.get("id", "")
    link = ""
    try:
        m, _ = _req("GET", f"{g}/{mid}", params={"fields": "permalink"}, headers={"Authorization": f"OAuth {tok}"})
        link = m.get("permalink", "")
    except SocialError:
        pass
    return {"url": link or "https://www.instagram.com/", "note": "", "id": mid}


def _tiktok_check(res: dict) -> dict:
    err = res.get("error") or {}
    if err.get("code") not in (None, "ok"):
        raise SocialError(f"TikTok: {err.get('message') or err.get('code')}")
    return res.get("data") or {}


def tiktok_chunks(size: int) -> tuple[int, int]:
    """TikTok's rules: one chunk up to 64 MB, else 10 MB chunks with the remainder added to the last one."""
    if size <= 64_000_000:
        return size, 1
    chunk = 10_000_000
    return chunk, size // chunk


def _publish_tiktok(video: Path) -> dict:
    """Sends the video to the TikTok app's inbox. You finish the post there (caption, sound, who can see it).
    This works before TikTok's audit and with a public account; direct posting would force private posts."""
    token = _tiktok_token()
    auth = {"Authorization": f"Bearer {token}"}
    size = video.stat().st_size
    chunk, count = tiktok_chunks(size)
    data = _tiktok_check(_req("POST", f"{TIKTOK}/post/publish/inbox/video/init/", headers=auth, json_body={
        "source_info": {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": chunk,
                        "total_chunk_count": count}})[0])
    url, pid = data["upload_url"], data["publish_id"]
    with video.open("rb") as fh:
        for i in range(count):
            start = i * chunk
            end = size - 1 if i == count - 1 else start + chunk - 1
            fh.seek(start)
            part = fh.read(end - start + 1)
            _req("PUT", url, body=part, length=len(part), timeout=1800, headers={
                "Content-Type": "video/mp4", "Content-Range": f"bytes {start}-{end}/{size}"})
    deadline = time.time() + 10 * 60
    while True:
        st = _tiktok_check(_req("POST", f"{TIKTOK}/post/publish/status/fetch/", headers=auth,
                                json_body={"publish_id": pid})[0])
        s = st.get("status")
        if s in ("SEND_TO_USER_INBOX", "PUBLISH_COMPLETE"):
            break
        if s == "FAILED":
            raise SocialError("TikTok rejected the video: " + str(st.get("fail_reason") or "unknown reason"))
        if time.time() > deadline:
            raise SocialError("TikTok took longer than 10 minutes to take the video.")
        time.sleep(_SLEEP)
    return {"url": "", "note": "Sent to your TikTok inbox. Open TikTok, tap the notification, paste the caption below "
                    "and post it from there.",
            "id": pid}


_SLEEP = 5
