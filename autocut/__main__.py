"""autocut: raw footage in, vertical shorts + trimmed long-form out.

    python -m autocut raw.mp4 -o out/
    python -m autocut clip1.mp4 clip2.mov clip3.mp4 -o out/     # several: also a highlight reel + one compilation
    python -m autocut talk.mp4 photo1.jpg photo2.jpg -o out/     # photos are worked into the videos

To use the app in a browser instead: python -m autocut.server
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import Options, run_many


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("-o", "--out", type=Path, default=Path("out"))
    p.add_argument("--shorts", type=int, default=3, help="max number of short clips")
    p.add_argument("--min-seconds", type=float, default=20)
    p.add_argument("--max-seconds", type=float, default=60)
    p.add_argument("--whisper-model", default="small", help="tiny/base/small/medium/large-v3")
    p.add_argument("--language", default=None, help="e.g. en, de (auto-detect if omitted)")
    p.add_argument("--no-captions", action="store_true")
    p.add_argument("--no-reel", action="store_true", help="several videos: skip the highlight reel")
    p.add_argument("--music", type=Path, default=None, help="music track for clips without talking")
    p.add_argument("--cap-style", default="bold", choices=["bold", "karaoke", "clean", "minimal"])
    p.add_argument("--cap-pos", default="lower", choices=["lower", "middle", "top"])
    p.add_argument("--cap-words", type=int, default=3)
    p.add_argument("--cap-color", default="#FACC15")
    p.add_argument("--framing", default="face", choices=["face", "center", "fit"])
    p.add_argument("--hook", action="store_true", help="big hook text on the first seconds of each short")
    p.add_argument("--no-zoom", action="store_true", help="no punch-in framing at jump cuts")
    args = p.parse_args()

    opts = Options(args.shorts, args.min_seconds, args.max_seconds, args.whisper_model, args.language,
                   captions=not args.no_captions,
                   combine=not args.no_reel, music=args.music is not None, cap_style=args.cap_style,
                   cap_pos=args.cap_pos, cap_words=args.cap_words, cap_color=args.cap_color, framing=args.framing,
                   hook_title=args.hook, zoom_cuts=not args.no_zoom)
    last = {}

    def show(step, label, frac=None):
        if last.get("label") != label:
            print(f"{step}/4 {label}…", flush=True)
            last["label"] = label

    result = run_many([(v, v.name) for v in args.videos], args.out, opts, show, args.music)
    for d in result["drafts"]:
        print(f"    {d['file']}  {d['seconds']:.0f}s  {d['title']}")
    print(f"done in {result['elapsed']}s ({result['plan_source']} picks) -> {args.out}/")


if __name__ == "__main__":
    main()
