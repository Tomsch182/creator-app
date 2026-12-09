# Creator App

Upload the footage you filmed today; the app cuts it into vertical shorts and a tightened long-form video, and puts
them in a review queue. Approving a draft uploads it to the accounts you connected: YouTube, a Facebook Page,
Instagram Reels and TikTok (inbox). Each platform needs a one-time developer app first: see
[SOCIAL_SETUP.md](SOCIAL_SETUP.md).

- **Online preview** (fake data, nothing is processed): https://tomsch182.github.io/creator-app/
- **Real app**: runs on your own computer, see below. Your videos never leave your computer
  (except the transcript text, if you add a Claude key).

## Run it on your computer

**Windows:** download this folder (green **Code** button → **Download ZIP**, then unzip it), and double-click
`start.bat`. The first time it installs Python, ffmpeg and the app's parts. If it says to, close the window and
double-click `start.bat` again. When it's ready, the app opens in your browser at http://localhost:8765.
Keep the black window open while you use the app; close it to stop.

**macOS / Linux:** needs Python 3.10+ and ffmpeg (`brew install python ffmpeg`), then:

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m autocut.server
```

### What to expect

- Processing takes roughly as long as the video itself on a typical laptop. The very first video also downloads the
  speech-recognition model (about 500 MB).
- Your answers in **Questions** set how many shorts, how long, captions on/off, language, and whether to make shorts,
  long-form or both.
- **Smart picks:** without a Claude API key, a simple picker takes the busiest stretches of talking. With one, Claude
  reads the transcript, picks the moments worth a short, writes titles and hooks, and cuts retakes and false starts from
  the long-form. Sign in with `ant auth login` (Claude Console account), or paste an API key from
  platform.claude.com in the app's **Settings**. Each video costs a few cents of API use.
- Everything is stored in the `library/` folder next to the app.

## Use the phone app away from home (optional)

The phone app connects straight to your computer over home Wi-Fi. To also reach it from anywhere (mobile data,
another Wi-Fi), the app can run a free **Cloudflare Tunnel** on your own Cloudflare account:

1. You need a domain in your Cloudflare account (any plan, including Free).
2. Double-click `tunnel-setup.bat` and type the address to use, e.g. `app.example.com`. A browser opens once to sign in
   to Cloudflare; pick the domain and click Authorize. The script creates the tunnel and the DNS record.
3. Close the app's black window and start `start.bat` again. From now on the app starts the tunnel by itself.
4. Open the phone app once on home Wi-Fi so it learns the address. Afterwards it uses Wi-Fi when the computer is
   reachable there and the internet address otherwise, switching by itself.

Safety: the tunnel only reaches a separate entrance (port 8766, this computer only) where pairing is switched off.
Only phones that were paired on home Wi-Fi get in, with their long random key; the 6-digit code can't be tried from the
internet. Tunnel log: `library/cloudflared.log`.

## How the cutting works (`autocut/`)

```
raw.mp4 ──► 1. transcribe (faster-whisper, local, word timestamps)
        ──► 2. plan (Claude picks short-clip moments + retakes to drop; heuristic fallback)
        ──► 3. shorts: 9:16 crop centred on the face (OpenCV), burned-in word captions
        ──► 4. long-form: dropped segments and pauses > 0.5 s cut out
```

| File | What it does |
|---|---|
| `autocut/server.py` | Local web app: serves `index.html`, takes uploads, runs one video at a time, serves drafts, posts approved drafts one upload at a time |
| `autocut/social.py` | Account sign-in (OAuth) and uploads for YouTube, Facebook Pages, Instagram and TikTok; keys and tokens in `social.json` |
| `autocut/pipeline.py` | One run of steps 1–4, used by the app and the command line |
| `autocut/transcribe.py`, `highlights.py`, `render.py` | The steps themselves |
| `index.html`, `support.js` | The app's screens. On GitHub Pages they run as a fake-data preview; served by `server.py` they use real uploads |
| `tools/sphinx_transcript.py` | Offline stand-in for Whisper, for testing without network (poor accuracy) |

Command line, without the app: `python -m autocut path\to\raw.mp4 -o out` (options: `--shorts 3`,
`--min-seconds 20`, `--max-seconds 60`, `--whisper-model small`, `--language en`, `--no-captions`).

## Status

| Piece | State |
|---|---|
| Upload → cut → review queue with playable, downloadable drafts | Working; tested end to end on synthetic footage with a stand-in transcript |
| Whisper transcription | Written, **not yet run on a real video** (test machine couldn't download the model) |
| Claude highlight / retake picking | Written, **not yet run** (no API credentials on the test machine); falls back to the simple picker on any error |
| Vertical crop + captions | Tested on synthetic footage; face-centring falls back to frame centre when no face is found |
| Long-form silence/retake trimming | Tested on synthetic footage, A/V stays in sync |
| Posting to YouTube / Facebook Page / Instagram / TikTok inbox | Written and tested against simulated platform answers, **not yet run against the real platforms**. YouTube uploads stay private until Google's audit; TikTok goes to your inbox for a final tap |
| Connect accounts, scheduling, reposting, teasers | Preview only |

## Known limits / next steps

- Crop is one fixed window per clip; a speaker who moves a lot will drift out of frame (next: per-second tracking).
- Hard cuts in the long-form can feel jumpy; next is short audio crossfades and optional zoom punch-ins.
- "Trim start and end" in the review queue is preview-only.
