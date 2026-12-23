#!/usr/bin/env python3
"""
Compare a coder's verification codes with the LLM on the borderline decisions.

    python scripts/compare_verification.py \
        outputs/precise_roles_full/results/run_<timestamp>/verification_sheet.csv \
        --exclusions data/validation/precise_roles_exclusions.csv

Takes a verified sheet, or a run folder to read its verification_sheet.csv, keeps the rows flagged borderline, leaves
out the (paper, code) decisions listed in the exclusions file, and writes one row
per remaining decision to verification_vs_llm_<run folder>.csv in the project
folder. The coder saw the LLM's codes, so this shows how often verification
changed them; it is not a measure of inter-coder reliability. No model calls.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.exclusions import load_exclusions, nfc  # noqa: E402

SUFFIX = "_decision"


def select(rows: list[dict], exclusions: dict) -> tuple[list[str], list[dict], dict[str, int]]:
    """Return the coder names, the compared rows and counts of the rows left out."""
    if not rows:
        raise SystemExit("The verification sheet is empty.")
    coders = [c[: -len(SUFFIX)] for c in rows[0] if c.endswith(SUFFIX) and c != "llm_decision"]
    if not coders:
        raise SystemExit("The verification sheet has no coder decision column.")

    out, left_out = [], {"excluded": 0, "not verified": 0, "unreadable": 0}
    for row in rows:
        if row["borderline"].strip().upper() != "TRUE":
            continue
        if (nfc(row["id"]), row["code"]) in exclusions:
            left_out["excluded"] += 1
            continue
        decisions = [row[c + SUFFIX].strip().lower() for c in coders]
        for value in decisions:
            if value not in ("", "present", "absent"):
                print(f"[WARN] Skipped, decision is '{value}': {row['code']}, {row['id']}")
        if any(value not in ("", "present", "absent") for value in decisions):
            left_out["unreadable"] += 1
            continue
        if not any(decisions):
            left_out["not verified"] += 1
            continue
        new = {"id": row["id"], "code": row["code"], "llm_decision": row["llm_decision"]}
        for coder, value in zip(coders, decisions):
            new[coder + SUFFIX] = value
        new["match"] = "yes" if all(d == row["llm_decision"] for d in decisions if d) else "no"
        for coder in coders:
            new[coder + "_reason"] = row.get(coder + "_reason", "")
        new["explanation"] = row.get("explanation", "")
        new["evidence"] = row.get("evidence", "")
        out.append(new)
    return coders, out, left_out


def summary(coders: list[str], rows: list[dict]) -> str:
    """Markdown table per coder: unchanged and changed decisions per code."""
    out = []
    for coder in coders:
        coded = [r for r in rows if r[coder + SUFFIX]]
        if not coded:
            continue
        out += [
            f"{coder} vs LLM (borderline decisions)",
            "",
            "| Code | Agreement | LLM absent -> present | LLM present -> absent |",
            "|---|---|---|---|",
        ]
        for code in dict.fromkeys(r["code"] for r in coded):
            mine = [r for r in coded if r["code"] == code]
            same = sum(r[coder + SUFFIX] == r["llm_decision"] for r in mine)
            added = sum(r["llm_decision"] == "absent" and r[coder + SUFFIX] == "present" for r in mine)
            removed = sum(r["llm_decision"] == "present" and r[coder + SUFFIX] == "absent" for r in mine)
            out.append(f"| {code} | {same}/{len(mine)} | {added} | {removed} |")
        same = sum(r[coder + SUFFIX] == r["llm_decision"] for r in coded)
        out += ["", f"Decisions in agreement: {same}/{len(coded)} ({same / len(coded):.0%})", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", type=Path, help="Verified sheet (CSV), or a run folder with verification_sheet.csv")
    ap.add_argument("--exclusions", type=Path, help="CSV of decisions to leave out: id, code, reason")
    ap.add_argument("--out", type=Path, help="Output file (default: in the project folder)")
    ap.add_argument("--force", action="store_true", help="Overwrite an existing output file")
    args = ap.parse_args(argv)

    path = args.sheet.resolve()
    if path.is_dir():
        path = path / "verification_sheet.csv"
    run_dir = path.parent
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")
    out_path = args.out or run_dir.parent.parent / f"verification_vs_llm_{run_dir.name}.csv"
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} already exists; rename it, or use --force to overwrite it.")

    with open(path, encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    exclusions = load_exclusions(args.exclusions, {r["code"] for r in sheet})
    coders, rows, left_out = select(sheet, exclusions)
    if not rows:
        raise SystemExit("No verified borderline decision to compare; nothing written.")

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(summary(coders, rows))
    print(f"Left out: {left_out['excluded']} excluded, {left_out['not verified']} not verified, "
          f"{left_out['unreadable']} unreadable")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
