"""autocut: raw talking-head footage in, vertical shorts + trimmed long-form out.

    python -m autocut raw.mp4 -o out/

To use the app in a browser instead: python -m autocut.server
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import Options, run


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("-o", "--out", type=Path, default=Path("out"))
    p.add_argument("--shorts", type=int, default=3, help="max number of short clips")
    p.add_argument("--min-seconds", type=float, default=20)
    p.add_argument("--max-seconds", type=float, default=60)
    p.add_argument("--whisper-model", default="small", help="tiny/base/small/medium/large-v3")
    p.add_argument("--language", default=None, help="e.g. en, de (auto-detect if omitted)")
    p.add_argument("--no-captions", action="store_true")
    args = p.parse_args()

    opts = Options(args.shorts, args.min_seconds, args.max_seconds, args.whisper_model, args.language,
                   captions=not args.no_captions)
    labels = {1: "1/4 transcribing…", 2: "2/4 picking highlights…", 3: "3/4 rendering shorts…", 4: "4/4 rendering long-form…"}
    result = run(args.video, args.out, opts, lambda step, _label: print(labels[step]))
    for d in result["drafts"]:
        print(f"    {d['file']}  {d['seconds']:.0f}s  {d['title']}")
    print(f"done in {result['elapsed']}s ({result['plan_source']} picks) -> {args.out}/")


if __name__ == "__main__":
    main()
