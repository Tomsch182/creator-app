"""Reach the app from anywhere through a Cloudflare Tunnel on your own Cloudflare account and domain.

One-time setup (tunnel-setup.bat runs this):   python -m autocut.tunnel setup app.example.com
  1. downloads cloudflared (Cloudflare's tunnel program) into cloudflared/ unless it is already installed,
  2. opens a browser to sign in to Cloudflare and pick the domain (once; saved in your user folder),
  3. creates a tunnel named "creator-app" and points app.example.com at it,
  4. writes library/tunnel.yml and library/remote.json.
After that the app (server.py) starts the tunnel by itself every time and stops it when you close the app.

The tunnel only reaches the app's internet entrance on port 8766 (this computer only), where pairing is switched off:
a phone must be paired on home Wi-Fi first.
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = ROOT / "library"
CONFIG = LIBRARY / "tunnel.yml"
REMOTE_FILE = LIBRARY / "remote.json"
LOG = LIBRARY / "cloudflared.log"
PID_FILE = LIBRARY / "cloudflared.pid"
NAME = "creator-app"
EXE = ROOT / "cloudflared" / ("cloudflared.exe" if os.name == "nt" else "cloudflared")
DOWNLOAD = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
CERT = Path.home() / ".cloudflared" / "cert.pem"

_proc: subprocess.Popen | None = None
_stop = threading.Event()


def public_url() -> str:
    """The app's internet address, like https://app.example.com/ ("" until set up)."""
    try:
        url = str(json.loads(REMOTE_FILE.read_text(encoding="utf-8")).get("url", ""))
    except (OSError, ValueError):
        return ""
    return url if url.startswith("https://") else ""


def cloudflared(download: bool = False) -> str:
    if EXE.exists():
        return str(EXE)
    found = shutil.which("cloudflared")
    if found:
        return found
    for d in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if d and (Path(d) / "cloudflared" / "cloudflared.exe").exists():
            return str(Path(d) / "cloudflared" / "cloudflared.exe")
    if not download:
        return ""
    if os.name != "nt":
        raise SystemExit("Install cloudflared first: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/")
    print("Downloading cloudflared, Cloudflare's tunnel program (about 60 MB, one time)...")
    EXE.parent.mkdir(exist_ok=True)
    tmp = EXE.with_suffix(".part")
    with urllib.request.urlopen(DOWNLOAD, timeout=60) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(tmp, EXE)
    return str(EXE)


def _run(exe: str, *args: str, check=True) -> subprocess.CompletedProcess:
    p = subprocess.run([exe, *args], capture_output=True, text=True)
    if check and p.returncode != 0:
        raise SystemExit(f"cloudflared {' '.join(args)} failed:\n{p.stdout}\n{p.stderr}")
    return p


def setup(hostname: str) -> None:
    hostname = hostname.strip().lower().removeprefix("https://").strip("/")
    if "." not in hostname or "/" in hostname:
        raise SystemExit(f"'{hostname}' is not a web address like app.example.com")
    exe = cloudflared(download=True)
    if not CERT.exists():
        print("\nA browser window opens: sign in to Cloudflare and click the domain "
              f"({hostname.split('.', 1)[1]}), then Authorize. Come back here afterwards.\n")
        p = subprocess.run([exe, "tunnel", "login"])
        if p.returncode != 0 or not CERT.exists():
            raise SystemExit("Cloudflare sign-in didn't finish. Run this again.")
    tunnels = json.loads(_run(exe, "tunnel", "list", "-o", "json", "-n", NAME).stdout or "[]") or []
    if not tunnels:
        print(f"Creating the tunnel '{NAME}'...")
        _run(exe, "tunnel", "create", NAME)
        tunnels = json.loads(_run(exe, "tunnel", "list", "-o", "json", "-n", NAME).stdout or "[]")
    tid = tunnels[0]["id"]
    creds = Path.home() / ".cloudflared" / f"{tid}.json"
    if not creds.exists():
        raise SystemExit(f"The tunnel '{NAME}' exists, but its key file ({creds}) is not on this computer. "
                         f"Delete the tunnel in the Cloudflare dashboard (Zero Trust > Networks > Tunnels) and run this again.")
    print(f"Pointing {hostname} at the tunnel...")
    p = _run(exe, "tunnel", "route", "dns", "--overwrite-dns", NAME, hostname, check=False)
    if p.returncode != 0:
        raise SystemExit(f"Couldn't point {hostname} at the tunnel. Is {hostname.split('.', 1)[1]} the domain you "
                         f"picked when signing in?\n{p.stdout}\n{p.stderr}")
    LIBRARY.mkdir(exist_ok=True)
    CONFIG.write_text(f"tunnel: {tid}\ncredentials-file: {json.dumps(str(creds))}\nno-autoupdate: true\n"
                      f"ingress:\n  - hostname: {hostname}\n    service: http://127.0.0.1:8766\n"
                      f"  - service: http_status:404\n", encoding="utf-8")
    REMOTE_FILE.write_text(json.dumps({"url": f"https://{hostname}/"}), encoding="utf-8")
    print(f"\nDone. Start the app with start.bat; the phone app then works from anywhere at https://{hostname}/\n"
          "Open the phone app once on home Wi-Fi so it learns the address.")


def start(port: int) -> bool:
    """Run the tunnel in the background while the app runs (restarting it if it stops). False if not set up."""
    exe = cloudflared()
    if not (exe and CONFIG.exists() and public_url()):
        return False

    _stop_old()

    def keep_running():
        global _proc
        wait = 2
        while not _stop.is_set():
            began = time.time()
            with LOG.open("a", encoding="utf-8") as log:
                log.write(f"\n--- starting tunnel {time.ctime()} ---\n")
                log.flush()
                flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                _proc = subprocess.Popen([exe, "tunnel", "--config", str(CONFIG), "run"],
                                         stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
                PID_FILE.write_text(str(_proc.pid), encoding="utf-8")
                _proc.wait()
            if _stop.is_set():
                break
            wait = 2 if time.time() - began > 300 else min(wait * 2, 120)
            print(f"The internet tunnel stopped (see {LOG}); restarting it in {wait} s.")
            _stop.wait(wait)

    atexit.register(stop)
    threading.Thread(target=keep_running, daemon=True).start()
    return True


def _stop_old() -> None:
    """A tunnel left running by an app window that was killed (start.bat stops the old copy that way)."""
    try:
        pid = int(PID_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        if "cloudflared" in out.lower():
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)


def stop() -> None:
    _stop.set()
    if _proc and _proc.poll() is None:
        _proc.terminate()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "setup":
        setup(sys.argv[2])
    else:
        raise SystemExit("usage: python -m autocut.tunnel setup app.example.com")
