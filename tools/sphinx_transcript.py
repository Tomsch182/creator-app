"""Offline stand-in for Whisper, for testing without network: writes <workdir>/transcript.json
using PocketSphinx (pip install pocketsphinx; English model bundled). Much worse accuracy than Whisper.

    python tools/sphinx_transcript.py raw.mp4 out/.work
"""
import json, subprocess, sys
from pathlib import Path
from pocketsphinx import Decoder

video, work = Path(sys.argv[1]), Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)
pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                     check=True, capture_output=True).stdout
d = Decoder(samprate=16000)
d.start_utt(); d.process_raw(pcm, full_utt=True); d.end_utt()
words = [(s.start_frame / 100, (s.end_frame + 1) / 100, s.word.split("(")[0]) for s in d.seg()
         if not s.word.startswith(("<", "[")) and s.word != "<sil>"]
segs, cur = [], []
for w in words:
    if cur and w[0] - cur[-1][1] > 0.7:
        segs.append(cur); cur = []
    cur.append(w)
if cur: segs.append(cur)
out = [{"id": i, "start": s[0][0], "end": s[-1][1], "text": " ".join(w[2] for w in s),
        "words": [{"start": a, "end": b, "text": t} for a, b, t in s]} for i, s in enumerate(segs)]
(work / "transcript.json").write_text(json.dumps(out, indent=1))
for s in out: print(f"[{s['id']}] {s['start']:.1f}-{s['end']:.1f}: {s['text']}")
