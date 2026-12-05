#!/usr/bin/env python3
"""Build/verify the three dependency-free, self-contained L03 HTML pages.

Usage: python Labs/scripts/build_all.py [--check]
Only Python's standard library is required. Reference generation is separate.
"""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "polynomial": {"/*MODEL*/": "model.js", "/*REFERENCE*/": "reference.json"},
    "gradient": {"/*MODEL*/": "model.js", "/*REFERENCE*/": "reference.json"},
    "regularisation": {"/*CSS*/": "style.css", "/*DATA*/": "reference.json", "/*JS*/": ("model.js", "ui.js")},
}

def expected_html(directory: Path, mapping: dict) -> str:
    page = (directory / "page.template").read_text(encoding="utf-8")
    if page.count("/*CHART*/") != 1:
        raise ValueError(f"{directory}: expected one chart helper marker")
    page = page.replace("/*CHART*/", (ROOT / "assets/chart.js").read_text(encoding="utf-8"))
    for marker, filenames in mapping.items():
        if page.count(marker) != 1:
            raise ValueError(f"{directory}: expected one {marker} marker")
        if isinstance(filenames, str):
            filenames = (filenames,)
        content = "\n".join((directory / fn).read_text(encoding="utf-8") for fn in filenames)
        page = page.replace(marker, content)
    return page

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if a generated HTML file is stale")
    args = parser.parse_args()
    failures = 0
    for name, mapping in CONFIG.items():
        directory = ROOT / "03_regression" / name
        actual = directory / "index.html"
        expected = expected_html(directory, mapping)
        if args.check:
            if not actual.exists() or actual.read_text(encoding="utf-8") != expected:
                failures += 1
                print(f"FAIL: {name} has a missing or stale index.html")
            else:
                print(f"PASS: {name} generated HTML is current")
        else:
            actual.write_text(expected, encoding="utf-8")
            print(f"BUILT: {actual.relative_to(ROOT)}")
    return 1 if failures else 0

if __name__ == "__main__":
    sys.exit(main())
