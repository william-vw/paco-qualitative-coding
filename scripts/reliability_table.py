#!/usr/bin/env python3
"""
Agreement and Krippendorff's alpha per code, from a comparison CSV.

    python scripts/reliability_table.py outputs/precise_roles_reliability/comparison_run_<timestamp>.csv

Each human coder column is compared with the LLM. Prints a table and writes
a reliability_table CSV next to the input (overwritten each time, since it only
derives from it). No model calls.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.compare_codes import compare, read_coding_sheet  # noqa: E402
from src.exclusions import load_exclusions  # noqa: E402
from src.krippendorf_helper import kripp_alpha_nominal  # noqa: E402

SUFFIX = "_decision"
COLUMNS = ["coder", "code", "agree", "n", "coder_present", "llm_present", "excluded", "alpha", "note"]


def table(comparison: pd.DataFrame) -> list[dict]:
    """One row per coder and code, highest alpha first."""
    coders = [c[: -len(SUFFIX)] for c in comparison.columns if c.endswith(SUFFIX) and c != "llm_decision"]
    rows = []
    for coder in coders:
        per_code = []
        for code, group in comparison.groupby("code", sort=False):
            pair = group[[coder + SUFFIX, "llm_decision"]]
            coded = pair[coder + SUFFIX] != ""
            excluded = group["excluded"] != "" if "excluded" in group else coded & False
            pair = pair[coded & ~excluded]
            n_excluded = int((coded & excluded).sum())
            if pair.empty and not n_excluded:
                continue
            human, llm = pair.iloc[:, 0], pair.iloc[:, 1]
            # With one value only, alpha says nothing about agreement.
            varies = pd.unique(pair.values.ravel()).size > 1
            per_code.append(
                {
                    "coder": coder,
                    "code": code,
                    "agree": int((human == llm).sum()),
                    "n": len(pair),
                    "coder_present": int((human == "present").sum()),
                    "llm_present": int((llm == "present").sum()),
                    "excluded": n_excluded,
                    "alpha": round(float(kripp_alpha_nominal(pair)), 3) if varies else None,
                    "note": "" if varies else ("no variation" if len(pair) else "all excluded"),
                }
            )
        rows += sorted(per_code, key=lambda r: -2 if r["alpha"] is None else r["alpha"], reverse=True)
    return rows


def render(rows: list[dict], comparison: pd.DataFrame) -> str:
    """Markdown table and summary lines per coder."""
    out = []
    for coder in dict.fromkeys(r["coder"] for r in rows):
        mine = [r for r in rows if r["coder"] == coder]
        out += [
            f"{coder} vs LLM",
            "",
            f"| Code | Agreement | {coder} present | LLM present | Excluded | Alpha |",
            "|---|---|---|---|---|---|",
        ]
        for r in mine:
            alpha = f"n/a ({r['note']})" if r["alpha"] is None else f"{r['alpha']:.2f}"
            out.append(f"| {r['code']} | {r['agree']}/{r['n']} | {r['coder_present']} | {r['llm_present']} | {r['excluded']} | {alpha} |")

        coded = comparison[comparison[coder + SUFFIX] != ""]
        if "excluded" in coded:
            coded = coded[coded["excluded"] == ""]
        same = coded[coder + SUFFIX] == coded["llm_decision"]
        per_paper = same.groupby(coded["id"]).all()
        alphas = [r["alpha"] for r in mine if r["alpha"] is not None]
        out += [
            "",
            f"Excluded decisions: {sum(r['excluded'] for r in mine)}",
            f"Decisions in agreement: {int(same.sum())}/{len(coded)} ({same.mean():.0%})",
            f"Papers with all codes matching: {int(per_paper.sum())}/{len(per_paper)}",
        ]
        if alphas:
            out.append(f"Mean alpha over codes with variation: {sum(alphas) / len(alphas):.2f}")
        out.append("")
    return "\n".join(out)


def report(comparison: pd.DataFrame, out_path: Path) -> None:
    """Print the table and write it to out_path."""
    rows = table(comparison)
    if not rows:
        raise SystemExit("No coded decisions.")
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(render(rows, comparison))
    print(f"Wrote {out_path}")


def report_after_run(
    coding_sheet: Path, run_dir: Path, out_path: Path, exclusions_path: Path | None = None
) -> None:
    """Called by run.py. A problem here is reported but never fails the run.

    Reads the coding sheet again, not an earlier comparison CSV, which may predate
    the latest codes.
    """
    try:
        if not coding_sheet.is_file():
            return  # compare_after_run already said so
        coders, sheet = read_coding_sheet(coding_sheet)
        with open(run_dir / "verification_sheet.csv", encoding="utf-8-sig", newline="") as f:
            model_rows = list(csv.DictReader(f))
        exclusions = load_exclusions(exclusions_path, {r["code"] for r in model_rows})
        columns, rows = compare(coders, sheet, model_rows, exclusions)
        report(pd.DataFrame(rows, columns=columns), out_path)
    except SystemExit as e:
        print(f"[reliability] Skipped: {e}")
    except Exception as e:  # the model output is already saved
        print(f"[reliability] Failed: {e}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="Comparison CSV, or a folder that holds comparison.csv")
    args = ap.parse_args(argv)

    path = args.path / "comparison.csv" if args.path.is_dir() else args.path
    if not path.is_file():
        raise SystemExit(f"File not found: {path}. Create it with scripts/compare_codes.py.")
    # Keep empty cells as "", which means "not coded".
    comparison = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    # comparison_run_x.csv -> reliability_table_run_x.csv
    report(comparison, path.with_name("reliability_table" + path.name.removeprefix("comparison")))


if __name__ == "__main__":
    main()
