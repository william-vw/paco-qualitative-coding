#!/usr/bin/env python3
"""
Final codes per paper: the coder's verification decision where there is one,
otherwise the LLM's.

    python scripts/final_codes.py \
        outputs/precise_roles_full/results/run_<timestamp>/verification_sheet.csv \
        --exclusions data/validation/precise_roles_exclusions.csv \
        --check data/validation/precise_roles_reliability.csv

Writes final_codes_<run folder>.csv (one row per paper, with its citation and full
title from data/citations.csv, and 'x' for each code present) and
final_codes_<run folder>_long.csv (one row per paper and code, with the source
of each decision) into the project folder. --check lists where another coding
sheet differs from the final codes; it changes nothing. --exclusions lists
excluded decisions that nobody verified. No model calls.

For the form-of-IT codes, final_codes_<run folder>.csv instead has one row per
paper and form ("Study Citation #", "Title", "Form of IT") for the analysis
notebook, with the form given as its code (e.g. Conventional).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.compare_codes import read_coding_sheet  # noqa: E402
from src.exclusions import load_exclusions, nfc  # noqa: E402

SUFFIX = "_decision"
CITATIONS = Path(__file__).resolve().parent.parent / "data" / "citations.csv"
IT_CODES = {"Mobile", "Conventional", "Immersive", "AI", "Conversational", "Game"}
# Column headings used in the analysis; other codes keep their own name.
ABBREVIATIONS = {
    "Predict": "P", "Recognize": "R", "Evaluate": "Ev", "Connect": "C",
    "Instruct": "I", "Support": "S", "Engage": "En",
}


def final_rows(sheet: list[dict], coder: str = "coder_a") -> list[dict]:
    """One row per paper and code with the final decision and where it came from."""
    column = coder + SUFFIX
    if not sheet or column not in sheet[0]:
        raise SystemExit(f"The sheet has no '{column}' column.")
    out = []
    for row in sheet:
        human = (row[column] or "").strip().lower()
        if human not in ("", "present", "absent"):
            raise SystemExit(f"Unexpected decision '{human}' at {row['code']}, id={row['id']}.")
        out.append(
            {
                "id": row["id"],
                "code": row["code"],
                "final_decision": human or row["llm_decision"],
                "source": coder if human else "llm",
                "llm_decision": row["llm_decision"],
                "borderline": row["borderline"],
            }
        )
    return out


def read_citations(path: Path) -> dict[str, tuple[str, str]]:
    """Return id -> (citation, title)."""
    if not path.is_file():
        raise SystemExit(f"No citations file at {path}")
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {nfc(r["id"]): (r["citation"].strip(), r["title"].strip()) for r in csv.DictReader(f)}


def wide(rows: list[dict], citations: dict[str, tuple[str, str]]) -> list[dict]:
    """One row per paper, sorted by citation, with 'x' for each code present."""
    missing = sorted({r["id"] for r in rows if not all(citations.get(nfc(r["id"]), ("",)))})
    if missing:
        raise SystemExit("No citation for:\n  " + "\n  ".join(missing))
    headings = {r["code"]: ABBREVIATIONS.get(r["code"], r["code"]) for r in rows}
    papers: dict[str, dict] = {}
    for r in rows:
        citation, title = citations[nfc(r["id"])]
        blank = {"Study Citation": citation, "Title": title, **{h: "" for h in headings.values()}}
        paper = papers.setdefault(r["id"], blank)
        if r["final_decision"] == "present":
            paper[headings[r["code"]]] = "x"
    return sorted(papers.values(), key=lambda p: p["Study Citation"].casefold())


def it_table(rows: list[dict], citations: dict) -> list[dict]:
    """One row per paper and form of IT, sorted by citation."""
    out = []
    for r in rows:
        if r["final_decision"] != "present":
            continue
        citation, title = citations.get(nfc(r["id"]), ("", ""))
        if not citation:
            raise SystemExit(f"No citation for: {r['id']}")
        # "Hopman et al. (2023)" -> "(Hopman et al., 2023)"
        name, _, year = citation.rpartition(" (")
        out.append({"Study Citation #": f"({name}, {year}", "Title": title, "Form of IT": r["code"]})
    return sorted(out, key=lambda r: r["Study Citation #"].casefold())


def write(path: Path, rows: list[dict], force: bool) -> None:
    if path.exists() and not force:
        raise SystemExit(f"{path} already exists; use --force to overwrite it.")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", type=Path, help="Verified sheet (CSV)")
    ap.add_argument("--coder", default="coder_a", help="Whose decisions override the LLM (default: coder_a)")
    ap.add_argument("--citations", type=Path, default=CITATIONS, help="CSV with id, citation and title")
    ap.add_argument("--exclusions", type=Path, help="CSV of excluded decisions: id, code, reason")
    ap.add_argument("--check", type=Path, action="append", default=[], help="Coding sheet to compare with")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output files")
    args = ap.parse_args(argv)

    path = args.sheet.resolve()
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = final_rows(list(csv.DictReader(f)), args.coder)

    stem = path.parent.parent.parent / f"final_codes_{path.parent.name}"
    citations = read_citations(args.citations)
    n_papers = len({r["id"] for r in rows})
    if {r["code"] for r in rows} == IT_CODES:
        table = it_table(rows, citations)
        without = n_papers - len({r["Study Citation #"] for r in table})
        if without:
            print(f"[WARN] {without} paper(s) have no form of IT and are not listed")
    else:
        table = wide(rows, citations)
    write(Path(f"{stem}.csv"), table, args.force)
    write(Path(f"{stem}_long.csv"), rows, args.force)

    by_coder = [r for r in rows if r["source"] != "llm"]
    changed = sum(r["final_decision"] != r["llm_decision"] for r in by_coder)
    print(f"{n_papers} papers, {len(rows)} decisions: {len(by_coder)} verified ({changed} changed), "
          f"{len(rows) - len(by_coder)} from the LLM alone")

    exclusions = load_exclusions(args.exclusions, {r["code"] for r in rows})
    for r in rows:
        if r["source"] == "llm" and (nfc(r["id"]), r["code"]) in exclusions:
            print(f"[CHECK] Excluded but not verified: {r['code']} = {r['llm_decision']}, {r['id']}")

    final = {(nfc(r["id"]), r["code"]): r["final_decision"] for r in rows}
    codes = list(dict.fromkeys(r["code"] for r in rows))
    for other in args.check:
        coders, sheet = read_coding_sheet(other)
        for pid, per_coder in sheet.items():
            for coder in coders:
                chosen = per_coder[coder]
                for code in codes:
                    decision = final.get((pid, code))
                    if chosen is None or decision is None:
                        continue
                    theirs = "present" if code in chosen else "absent"
                    if theirs != decision:
                        print(f"[DIFF] {code}: {coder} {theirs}, final {decision}, {pid}")


if __name__ == "__main__":
    main()
