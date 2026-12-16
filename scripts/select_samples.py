#!/usr/bin/env python3
"""
Draw the random paper samples for the PRECISE LLM-assisted coding workflow.

One shuffle of all papers, with a fixed seed, is split by position:
  positions  1-5   -> pilot      (prompt calibration, Coder A + LLM)
  positions  6-20  -> reliability (independent coding by Coder B)
  positions 21-25  -> reserve    (optional second pilot round; never overlaps reliability)
The remaining papers have no special role; all papers are still coded by the
LLM and verified by Coder A.

Usage
-----
  # Draw (choose the seed once, before seeing any LLM output, and record it)
  python3 select_samples.py --papers-dir "PRECISE 2027/related work" --seed 20261216

  # Replace an unusable paper (e.g. failed text extraction) with the next
  # unused paper in the shuffled order; the swap is logged in the output file
  python3 select_samples.py --update samples.json --replace "<paper id>" --reason "PDF text extraction failed"

The papers folder must contain only the included papers: every PDF in it is
part of the draw. Paper ids are the PDF file names without the .pdf extension. Sorting uses
Unicode NFC normalisation and case-folding, so the same seed gives the same
result on macOS, Windows and Linux.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_VERSION = "1.0"
N_PILOT = 5
N_RELIABILITY = 15
N_RESERVE = 5

def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def sort_key(s: str) -> str:
    return nfc(s).casefold()


def list_papers(papers_dir: Path) -> list[str]:
    ids = [nfc(p.stem) for p in papers_dir.iterdir()
           if p.is_file() and p.suffix.lower() == ".pdf"]
    return sorted(ids, key=sort_key)


def draw(args: argparse.Namespace) -> dict:
    papers_dir = Path(args.papers_dir).expanduser()
    if not papers_dir.is_dir():
        sys.exit(f"Papers folder not found: {papers_dir}")

    ids = list_papers(papers_dir)
    needed = N_PILOT + N_RELIABILITY + N_RESERVE
    if len(ids) < needed:
        sys.exit(f"Only {len(ids)} papers found; at least {needed} are needed.")
    if args.expected is not None and len(ids) != args.expected:
        sys.exit(f"Found {len(ids)} papers but expected {args.expected}. "
                 "Check the folder before drawing: it should contain only the included papers.")

    order = random.Random(args.seed).sample(ids, len(ids))
    pilot = order[:N_PILOT]
    reliability = order[N_PILOT:N_PILOT + N_RELIABILITY]
    reserve = order[N_PILOT + N_RELIABILITY:needed]

    return {
        "script_version": SCRIPT_VERSION,
        "drawn_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "method": ("Papers sorted by NFC-normalised, case-folded file name; one shuffle with "
                   "Python random.Random(seed).sample; split by position: "
                   f"1-{N_PILOT} pilot, {N_PILOT + 1}-{N_PILOT + N_RELIABILITY} reliability, "
                   f"{N_PILOT + N_RELIABILITY + 1}-{needed} reserve."),
        "papers_dir": str(papers_dir),
        "n_papers": len(ids),
        "sorted_input": ids,
        "shuffled_order": order,
        "pilot": pilot,
        "reliability": reliability,
        "reserve": reserve,
        "replacements": [],
    }


def replace(data: dict, paper_id: str, reason: str) -> dict:
    paper_id = nfc(paper_id)
    sets = {name: data[name] for name in ("pilot", "reliability", "reserve")}
    where = [name for name, members in sets.items() if paper_id in members]
    if not where:
        sys.exit(f"'{paper_id}' is not in the pilot, reliability or reserve set.")
    set_name = where[0]

    used = set(data["pilot"]) | set(data["reliability"]) | set(data["reserve"])
    used |= {r["removed"] for r in data["replacements"]}
    candidates = [p for p in data["shuffled_order"] if p not in used]
    if not candidates:
        sys.exit("No unused papers left to draw a replacement from.")
    new_id = candidates[0]

    members = data[set_name]
    members[members.index(paper_id)] = new_id
    data["replacements"].append({
        "set": set_name,
        "removed": paper_id,
        "replacement": new_id,
        "reason": reason,
        "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": "next unused paper in the shuffled order",
    })
    print(f"Replaced in {set_name}: '{paper_id}' -> '{new_id}'")
    return data


def write_outputs(data: dict, out_json: Path) -> None:
    out_json.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--papers-dir", help="Folder with one PDF per included paper")
    ap.add_argument("--seed", type=int, help="Random seed; choose once and record it")
    ap.add_argument("--expected", type=int, default=51, help="Expected number of papers (default 51)")
    ap.add_argument("--out", default="samples.json", help="Output JSON file")
    ap.add_argument("--update", help="Existing samples JSON to update with a replacement")
    ap.add_argument("--replace", help="Paper id to replace (use with --update)")
    ap.add_argument("--reason", default="", help="Why the paper is replaced")
    ap.add_argument("--force", action="store_true", help="Overwrite an existing output file")
    args = ap.parse_args()

    if args.update:
        if not args.replace or not args.reason:
            sys.exit("--update needs --replace and --reason.")
        path = Path(args.update).expanduser()
        data = json.loads(path.read_text(encoding="utf-8"))
        write_outputs(replace(data, args.replace, args.reason), path)
        return

    if args.papers_dir is None or args.seed is None:
        sys.exit("Drawing needs --papers-dir and --seed.")
    out = Path(args.out).expanduser()
    if out.exists() and not args.force:
        sys.exit(f"{out} already exists. A sample should be drawn only once; "
                 "use --update for replacements, or --force to overwrite.")
    data = draw(args)
    write_outputs(data, out)
    print(f"\nSeed {data['seed']}, {data['n_papers']} papers")
    for name in ("pilot", "reliability", "reserve"):
        print(f"\n{name.capitalize()} ({len(data[name])}):")
        for pid in data[name]:
            print(f"  - {pid}")


if __name__ == "__main__":
    main()
