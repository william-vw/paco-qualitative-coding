#!/usr/bin/env python3
"""
Put human and LLM codes side by side, one row per paper and code.

    python scripts/compare_codes.py data/validation/precise_roles_pilot.csv \
        outputs/precise_roles_pilot/results/run_<timestamp>

Reads a coding sheet and the run's verification_sheet.csv and writes
comparison.csv into the run folder (or to --out). Neither input is changed, and an
existing comparison CSV is only overwritten with --force. No model calls.
"""

from __future__ import annotations

import argparse
import csv
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.exclusions import load_exclusions  # noqa: E402
from src.utils import parse_labels_cell  # noqa: E402

# Copied unchanged from the verification sheet, after the decisions.
MODEL_COLUMNS = ["borderline", "evidence", "evidence_verbatim_ok", "explanation", "feature_figure", "figure_evidence"]


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip())


def read_coding_sheet(path: Path) -> tuple[list[str], dict[str, dict]]:
    """Return the coder names and id -> {coder: set of codes, or None if not coded}."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if "id" not in fields:
            raise SystemExit(f"{path} has no 'id' column.")
        coders = [c for c in fields if c not in ("id", "title")]
        if not coders:
            raise SystemExit(f"{path} has no coder column.")
        sheet = {}
        for row in reader:
            if None in row:
                raise SystemExit(
                    f"{path}: row '{row['id']}' has more cells than the header. "
                    'Put quotes around cells that contain commas, e.g. "Predict, Support".'
                )
            codes = {}
            for coder in coders:
                cell = (row[coder] or "").strip()
                if not cell:
                    codes[coder] = None
                elif cell.lower() == "n/a":
                    codes[coder] = set()
                else:
                    codes[coder] = set(parse_labels_cell(cell, allow_multilabel=True)) - {"n/a"}
            sheet[_nfc(row["id"])] = codes
    return coders, sheet


def compare(
    coders: list[str], sheet: dict, model_rows: list[dict], exclusions: dict | None = None
) -> tuple[list[str], list[dict]]:
    """Join the coding sheet with the model's per-code rows."""
    universe = {r["code"] for r in model_rows}
    for pid, codes in sheet.items():
        for coder, chosen in codes.items():
            unknown = sorted((chosen or set()) - universe)
            if unknown:
                raise SystemExit(f"Unknown codes at id={pid}, {coder}: {unknown}")

    names = {c: c.lower() for c in coders}
    columns = (
        ["id", "code"]
        + [f"{names[c]}_decision" for c in coders]
        + ["llm_decision", "match", "excluded"]
        + MODEL_COLUMNS
        + [f"{names[c]}_reason" for c in coders]
    )

    rows = []
    for model in model_rows:
        codes = sheet.get(_nfc(model["id"]))
        if codes is None:
            continue
        # .get: sheets from runs made before a column was added lack it
        row = {k: model.get(k, "") for k in ["id", "code", "llm_decision", *MODEL_COLUMNS]}
        decisions = []
        for coder in coders:
            chosen = codes[coder]
            decision = "" if chosen is None else ("present" if model["code"] in chosen else "absent")
            row[f"{names[coder]}_decision"] = decision
            row[f"{names[coder]}_reason"] = ""
            if decision:
                decisions.append(decision)
        row["excluded"] = (exclusions or {}).get((_nfc(model["id"]), model["code"]), "")
        if decisions and not row["excluded"]:
            row["match"] = "yes" if all(d == model["llm_decision"] for d in decisions) else "no"
        else:
            row["match"] = ""
        rows.append(row)
    return columns, rows


def compare_after_run(
    coding_sheet: Path, run_dir: Path, out_path: Path | None = None, exclusions_path: Path | None = None
) -> None:
    """Called by run.py. A problem here is reported but never fails the run."""
    try:
        if not coding_sheet.is_file():
            print(f"[compare] Skipped: no coding sheet at {coding_sheet}")
            return
        _, sheet = read_coding_sheet(coding_sheet)
        if all(chosen is None for codes in sheet.values() for chosen in codes.values()):
            print(f"[compare] Skipped: {coding_sheet.name} has no codes yet.")
            return
        out_args = ["--out", str(out_path)] if out_path else []
        if exclusions_path:
            out_args += ["--exclusions", str(exclusions_path)]
        main([str(coding_sheet), str(run_dir), *out_args])
    except SystemExit as e:
        print(f"[compare] Skipped: {e}")
    except Exception as e:  # the model output is already saved
        print(f"[compare] Failed: {e}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("coding_sheet", type=Path, help="CSV with 'id' and one column per coder")
    ap.add_argument("run_dir", type=Path, help="Run folder that holds verification_sheet.csv")
    ap.add_argument("--force", action="store_true", help="Overwrite an existing comparison CSV")
    ap.add_argument("--out", type=Path, help="Output file (default: comparison.csv in the run folder)")
    ap.add_argument("--exclusions", type=Path, help="CSV of decisions to leave out: id, code, reason")
    args = ap.parse_args(argv)

    model_path = args.run_dir / "verification_sheet.csv"
    for path in (args.coding_sheet, model_path):
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")
    out_path = args.out or args.run_dir / "comparison.csv"
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} already exists; rename it, or use --force to overwrite it.")

    coders, sheet = read_coding_sheet(args.coding_sheet)
    with open(model_path, encoding="utf-8-sig", newline="") as f:
        model_rows = list(csv.DictReader(f))

    exclusions = load_exclusions(args.exclusions, {r["code"] for r in model_rows})
    columns, rows = compare(coders, sheet, model_rows, exclusions)

    model_ids = {_nfc(r["id"]) for r in model_rows}
    for pid in sorted(set(sheet) - model_ids):
        print(f"[WARN] In the coding sheet, but not coded by the model: {pid}")
    extra = model_ids - set(sheet)
    if extra:
        print(f"[WARN] {len(extra)} paper(s) coded by the model are not in the coding sheet:")
        for pid in sorted(extra):
            print(f"         {pid}")
    if not rows:
        raise SystemExit("No paper is in both files; nothing written.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so that Excel shows accents and dashes correctly.
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    n_papers = len({r["id"] for r in rows})
    n_no = sum(r["match"] == "no" for r in rows)
    print(f"Wrote {out_path}: {n_papers} paper(s), {len(rows)} rows, {n_no} disagreement(s), "
          f"{sum(bool(r['excluded']) for r in rows)} excluded.")


if __name__ == "__main__":
    main()
