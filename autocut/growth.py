"""Posting schedule, learned posting times, and which posts did well enough to run again.

Pure logic on the Settings (library/settings.json) and the posts saved in each job; the server runs the threads
that use it (see server.py: scheduler, stats_loop). All times are this computer's local time.

Settings used:
  freq            daily | few | approve | auto   (approve = post the moment you approve, no schedule)
  sched.<platform>.days / .time                  days 0=Mon..6=Sun (used with "few"), time "HH:MM"
  smart           learn each platform's best hour from your own views ("auto" always does)
  repost, threshold ("2x"), cooldown ("30 days"), maxRe ("2")
  promo, teasers, delay ("Same day" | "1 day after" | "2 days after"), cta
"""
from __future__ import annotations

import statistics
import time
from datetime import datetime, timedelta

DAY = 86400.0
PLATFORMS = ("youtube", "instagram", "facebook", "tiktok")
DEFAULT_SCHED = {"youtube": {"days": list(range(7)), "time": "18:00"},
                 "instagram": {"days": list(range(7)), "time": "12:30"},
                 "facebook": {"days": [0, 2, 4], "time": "18:00"},
                 "tiktok": {"days": list(range(7)), "time": "19:00"}}
MIN_LEARN = 8        # GUESS: posts with views a platform needs before its best hour is trusted
MIN_MEDIAN = 5       # posts a platform needs before "beats your usual views" means anything
SETTLED = 2 * DAY    # views are compared once a post is at least this old


def _hm(s: str) -> tuple[int, int]:
    try:
        h, m = str(s).split(":")[:2]
        return max(0, min(23, int(h))), max(0, min(59, int(m)))
    except (ValueError, TypeError):
        return 18, 0


def scheduled(st: dict) -> bool:
    """Do approved drafts wait for a slot, or post right away?"""
    return (st or {}).get("freq", "daily") != "approve"


def plat_sched(st: dict, platform: str) -> dict:
    s = dict(DEFAULT_SCHED.get(platform, {"days": list(range(7)), "time": "18:00"}))
    s.update(((st or {}).get("sched") or {}).get(platform) or {})
    return s


def slot_time(st: dict, platform: str, learned: dict) -> tuple[int, int]:
    """The time of day a platform posts at: the learned best hour if smart times are on and known, else the set one."""
    st = st or {}
    if (st.get("smart") or st.get("freq") == "auto") and platform in learned:
        return _hm(learned[platform]["time"])
    return _hm(plat_sched(st, platform).get("time", "18:00"))


def post_days(st: dict, platform: str) -> list[int]:
    st = st or {}
    if st.get("freq", "daily") in ("daily", "auto"):
        return list(range(7))
    days = [int(d) for d in plat_sched(st, platform).get("days") or [] if str(d).isdigit() and 0 <= int(d) <= 6]
    return days or list(range(7))


def next_slot(st: dict, platform: str, after: float, taken: set[int], learned: dict | None = None,
              horizon: int = 120) -> float:
    """First free posting slot for this platform after `after` (epoch seconds). One post per platform per slot."""
    hh, mm = slot_time(st, platform, learned or {})
    days = set(post_days(st, platform))
    start = datetime.fromtimestamp(after)
    for k in range(horizon):
        d = (start + timedelta(days=k)).date()
        if d.weekday() not in days:
            continue
        t = datetime(d.year, d.month, d.day, hh, mm).timestamp()
        if t > after and int(t // 60) not in taken:
            return t
    return after + 60   # nothing free for months: just post


def taken_slots(jobs: list[dict], platform: str) -> set[int]:
    """Minutes already used by a scheduled or sent post on this platform."""
    out = set()
    for job in jobs:
        for dr in job.get("drafts") or []:
            p = (dr.get("posts") or {}).get(platform) or {}
            if p.get("status") in ("scheduled", "queued", "posting", "done") and p.get("slot"):
                out.add(int(float(p["slot"]) // 60))
    return out


def teaser_delay(st: dict) -> float:
    return {"Same day": 0.0, "1 day after": DAY, "2 days after": 2 * DAY}.get((st or {}).get("delay"), 0.0)


def long_time(job: dict) -> float | None:
    """When the job's long-form goes (or went) out first, on any platform; None while it isn't approved."""
    times = []
    for dr in job.get("drafts") or []:
        if dr.get("kind") != "Long-form":
            continue
        for p in (dr.get("posts") or {}).values():
            if p.get("status") in ("scheduled", "queued", "posting", "done"):
                t = p.get("slot") or p.get("at")
                if t:
                    times.append(float(t))
    return min(times) if times else None


# ---------- views: learned times and top performers ----------

def _posts_with_views(jobs: list[dict], now: float):
    """(job, draft, platform, post) for every post whose views were read and that's old enough to compare."""
    for job in jobs:
        for dr in job.get("drafts") or []:
            for platform, p in (dr.get("posts") or {}).items():
                if p.get("status") == "done" and isinstance(p.get("views"), (int, float)) and p.get("at") \
                        and now - float(p["at"]) >= SETTLED:
                    yield job, dr, platform, p


def learn_times(jobs: list[dict], now: float | None = None) -> dict:
    """Per platform, the hour whose posts beat that platform's median by the most. Needs MIN_LEARN posts with views,
    and at least two posts in the winning hour. {platform: {"time": "HH:00", "posts": n}}"""
    now = now or time.time()
    by: dict[str, list[tuple[int, float]]] = {}
    for _, dr, platform, p in _posts_with_views(jobs, now):
        by.setdefault(platform, []).append((datetime.fromtimestamp(float(p.get("slot") or p["at"])).hour,
                                            float(p["views"])))
    out = {}
    for platform, rows in by.items():
        if len(rows) < MIN_LEARN:
            continue
        med = statistics.median(v for _, v in rows) or 1.0
        hours: dict[int, list[float]] = {}
        for h, v in rows:
            hours.setdefault(h, []).append(v / med)
        good = {h: statistics.mean(r) for h, r in hours.items() if len(r) >= 2}
        if good:
            best = max(good, key=good.get)
            out[platform] = {"time": f"{best:02d}:00", "posts": len(rows), "lift": round(good[best], 2)}
    return out


def medians(jobs: list[dict], now: float | None = None, window: float = 60 * DAY) -> dict:
    """Median views per platform over recent shorts (the yardstick for "beats your usual views")."""
    now = now or time.time()
    by: dict[str, list[float]] = {}
    for _, dr, platform, p in _posts_with_views(jobs, now):
        if dr.get("kind") != "Long-form" and now - float(p["at"]) <= window:
            by.setdefault(platform, []).append(float(p["views"]))
    return {k: {"median": statistics.median(v), "posts": len(v)} for k, v in by.items() if len(v) >= MIN_MEDIAN}


def repost_candidates(jobs: list[dict], st: dict, connected: list[str], now: float | None = None) -> list[dict]:
    """Shorts that reached threshold x the platform median. For each: where to run it again, i.e. connected
    platforms it was never posted to, plus platforms it was posted to more than `cooldown` days ago.
    Respects "at most N per week" (counting reposts already made in the last 7 days). Best first."""
    now = now or time.time()
    st = st or {}
    mult = {"1.5x": 1.5, "2x": 2.0, "3x": 3.0}.get(st.get("threshold"), 2.0)
    try:
        cooldown = int(str(st.get("cooldown", "30")).split()[0]) * DAY
    except ValueError:
        cooldown = 30 * DAY
    try:
        per_week = int(st.get("maxRe", 2))
    except ValueError:
        per_week = 2
    made = sum(1 for j in jobs for dr in j.get("drafts") or []
               if dr.get("repost_of") and now - float(dr.get("created_at") or 0) < 7 * DAY)
    room = per_week - made
    if room <= 0:
        return []
    med = medians(jobs, now)
    want = [p for p in ((st.get("shortsTo") or list(PLATFORMS))) if p in connected]
    # Already reposted (or itself a repost): don't stack copies of copies.
    reposted = {(j["id"], dr.get("repost_of")) for j in jobs for dr in j.get("drafts") or [] if dr.get("repost_of")}
    found = []
    for job in jobs:
        for dr in job.get("drafts") or []:
            if dr.get("kind") == "Long-form" or dr.get("repost_of") or (job["id"], dr["id"]) in reposted:
                continue
            posts = dr.get("posts") or {}
            best = 0.0
            for platform, p in posts.items():
                m = med.get(platform)
                if (m and p.get("status") == "done" and isinstance(p.get("views"), (int, float))
                        and now - float(p.get("at") or now) >= SETTLED and p["views"] >= mult * max(m["median"], 1)):
                    best = max(best, p["views"] / max(m["median"], 1))
            if not best:
                continue
            to = [k for k in want if (posts.get(k) or {}).get("status") != "done"
                  or now - float(posts[k].get("at") or now) >= cooldown]
            if to:
                found.append({"job": job["id"], "draft": dr["id"], "to": to, "lift": round(best, 2)})
    found.sort(key=lambda c: -c["lift"])
    return found[:room]
