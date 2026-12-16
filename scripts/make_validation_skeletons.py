#!/usr/bin/env python3
"""
Write empty coding sheets for the pilot and reliability papers.

    python scripts/make_validation_skeletons.py --prefix precise_roles

Reads data/samples.json (from select_samples.py) and writes
data/validation/<prefix>_pilot.csv and <prefix>_reliability.csv with the paper
ids, titles and empty coder columns. A file that already holds codes is never
overwritten.
"""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SHEETS = {
    "pilot": ["coder_A"],
    "reliability": ["coder_A_verified", "coder_B"],
}


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def load_papers(text_dir: Path) -> dict[str, tuple[str, str]]:
    """NFC id -> (id as PACO sees it, title) from the converted JSON files."""
    papers = {}
    for path in text_dir.glob("*.json"):
        obj = json.loads(path.read_text(encoding="utf-8"))
        pid = str(obj.get("id", path.stem)).strip()
        papers[_nfc(pid)] = (pid, str(obj.get("title") or pid))
    return papers


def has_codes(path: Path, coders: list[str]) -> bool:
    if not path.exists():
        return False
    with open(path, encoding="utf-8-sig", newline="") as f:
        return any((row.get(c) or "").strip() for row in csv.DictReader(f) for c in coders)


def write_skeletons(samples: dict, papers: dict, out_dir: Path, prefix: str) -> list[Path]:
    # Check everything first, so that nothing is written if anything is wrong.
    paths = {name: out_dir / f"{prefix}_{name}.csv" for name in SHEETS}
    for name, coders in SHEETS.items():
        unknown = [p for p in samples[name] if _nfc(p) not in papers]
        if unknown:
            raise SystemExit(f"No converted paper for these {name} ids: {unknown}")
        if has_codes(paths[name], coders):
            raise SystemExit(f"{paths[name]} already holds codes; move it away first.")

    written = []
    for name, coders in SHEETS.items():
        path = paths[name]
        # utf-8-sig so that Excel reads accented and curly characters in ids correctly
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "title", *coders])
            for sample_id in samples[name]:
                writer.writerow([*papers[_nfc(sample_id)], *[""] * len(coders)])
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=REPO / "data/samples.json")
    parser.add_argument("--text-dir", type=Path, default=REPO / "data/text/precise_all")
    parser.add_argument("--out-dir", type=Path, default=REPO / "data/validation")
    parser.add_argument("--prefix", required=True, help="e.g. precise_roles or precise_itform")
    args = parser.parse_args()

    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    for path in write_skeletons(samples, load_papers(args.text_dir), args.out_dir, args.prefix):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
