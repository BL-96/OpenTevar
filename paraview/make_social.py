#!/usr/bin/env python3
"""Turn the ParaView deployment movie into a LinkedIn-style clip.

    python paraview/make_social.py deployment.mp4 linkedin.mp4 \
        --title "Virtual TEVAR" --subtitle "GORE C-TAG 4545150 | Abaqus/Explicit"

4:5 (1080x1350) is the feed format that takes the most screen on mobile; the
render is letterboxed on a dark canvas, title on top, caption at the bottom,
fade in/out. Needs ``ffmpeg`` on the PATH (not bundled: ``winget install ffmpeg``).
Render the source with ``make_video.py --resolution 1920x1080 --fps 30`` first.
"""
import argparse
import shutil
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--title", default="Virtual endografting")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--size", default="1080x1350")
    ap.add_argument("--font", default=r"C\:/Windows/Fonts/arial.ttf",
                    help="ffmpeg drawtext fontfile (colon escaped)")
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        print("ffmpeg not found on PATH", file=sys.stderr)
        return 1
    w, h = map(int, a.size.split("x"))
    t = lambda s: s.replace("'", "").replace(":", r"\:")  # noqa: E731
    vf = (f"scale={w}:-2,pad={w}:{h}:0:(oh-ih)/2:color=0x0b1220,"
          f"drawtext=fontfile='{a.font}':text='{t(a.title)}':fontcolor=white:"
          f"fontsize=56:x=(w-tw)/2:y=90,"
          f"drawtext=fontfile='{a.font}':text='{t(a.subtitle)}':fontcolor=0x9fb3c8:"
          f"fontsize=34:x=(w-tw)/2:y={h}-120,fade=in:0:15")
    cmd = ["ffmpeg", "-y", "-i", a.src, "-vf", vf, "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "18", "-an", a.dst]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
