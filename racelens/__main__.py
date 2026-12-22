import argparse

from .build import season

p = argparse.ArgumentParser(prog="racelens", description="Build the F1 race dashboard")
p.add_argument("--year", type=int, help="default: the newest season with a finished race")
p.add_argument("--only", nargs="*", help='race names, for example "Monaco" "Abu Dhabi"')
p.add_argument("--out", default="site/index.html")
a = p.parse_args()
season(a.year, a.out, a.only)
