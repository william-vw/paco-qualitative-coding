#!/usr/bin/env python3
"""
Compare the codes of two LLM runs, one row per paper and code.

    python scripts/compare_runs.py outputs/precise_roles_pilot/results/run_<old> \
        outputs/precise_roles_pilot/results/run_<new>

Reads each run's verification_sheet.csv and writes runs_<old>_vs_<new>.csv into
the project folder of the second run (or to --out). Neither run is changed, and
an existing file is only overwritten with --force. No model calls.
"""

from __future__ import annotations

import argparse
import csv
import sys
import unicodedata
from collections import Counter
from pathlib import Path

# Shown per run, after the decisions.
RUN_COLUMNS = ["borderline", "evidence", "explanation", "feature_figure"]
COLUMNS = ["id", "code", "a_decision", "b_decision", "match"] + [
    f"{run}_{col}" for col in RUN_COLUMNS for run in ("a", "b")
]


def read_run(run_dir: Path) -> dict[tuple[str, str], dict]:
    """Return (id, code) -> verification sheet row."""
    path = run_dir / "verification_sheet.csv"
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {(unicodedata.normalize("NFC", r["id"].strip()), r["code"]): r for r in csv.DictReader(f)}


def compare(a: dict, b: dict) -> list[dict]:
    """One row per (id, code) found in both runs, in the order of run a."""
    rows = []
    for key, first in a.items():
        if key not in b:
            continue
        second = b[key]
        row = {
            "id": key[0],
            "code": key[1],
            "a_decision": first["llm_decision"],
            "b_decision": second["llm_decision"],
            "match": "yes" if first["llm_decision"] == second["llm_decision"] else "no",
        }
        for col in RUN_COLUMNS:
            # .get: older runs lack some columns
            row[f"a_{col}"] = first.get(col, "")
            row[f"b_{col}"] = second.get(col, "")
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> str:
    """Changed decisions per code and in total."""
    changed = [r for r in rows if r["match"] == "no"]
    added = Counter(r["code"] for r in changed if r["b_decision"] == "present")
    removed = Counter(r["code"] for r in changed if r["b_decision"] == "absent")
    out = [f"{'code':<16}{'same':>8}{'added':>7}{'removed':>9}"]
    for code in dict.fromkeys(r["code"] for r in rows):
        n = sum(r["code"] == code for r in rows)
        same = f"{n - added[code] - removed[code]}/{n}"
        out.append(f"{code:<16}{same:>8}{added[code]:>7}{removed[code]:>9}")
    out.append(f"Decisions in agreement: {len(rows) - len(changed)}/{len(rows)}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", type=Path, help="First (older) run folder")
    ap.add_argument("run_b", type=Path, help="Second (newer) run folder")
    ap.add_argument("--out", type=Path, help="Output CSV")
    ap.add_argument("--force", action="store_true", help="Overwrite an existing output CSV")
    args = ap.parse_args(argv)

    run_a, run_b = args.run_a.resolve(), args.run_b.resolve()
    # run folder -> results -> project folder
    out_path = args.out or run_b.parent.parent / f"runs_{run_a.name}_vs_{run_b.name}.csv"
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} already exists; rename it, or use --force to overwrite it.")

    a, b = read_run(run_a), read_run(run_b)
    for name, keys in (("first", set(a) - set(b)), ("second", set(b) - set(a))):
        if keys:
            papers = sorted({pid for pid, _ in keys})
            print(f"[WARN] {len(keys)} row(s) only in the {name} run, not compared: {'; '.join(papers)}")

    rows = compare(a, b)
    if not rows:
        raise SystemExit("The runs share no paper and code; nothing written.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so that Excel shows accents and dashes correctly.
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(summary(rows))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
