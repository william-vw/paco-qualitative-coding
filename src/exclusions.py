"""
Decisions left out of the disagreement report and of agreement scores.

The exclusions file is a CSV with one row per paper and code (id, code, reason,
and optionally note), e.g. for evidence that appears only in a figure, which the
model cannot read. An exclusion applies to every coder, whether or not they agree.
"""

from __future__ import annotations

import csv
import unicodedata
from pathlib import Path


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip())


def load_exclusions(path: Path | None, codes: set[str] | None = None) -> dict[tuple[str, str], str]:
    """Return (id, code) -> reason. With `codes`, unknown codes are refused."""
    if path is None:
        return {}
    if not path.is_file():
        raise SystemExit(f"No exclusions file at {path}")
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = {"id", "code", "reason"} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path} lacks the column(s): {', '.join(sorted(missing))}")
        out: dict[tuple[str, str], str] = {}
        for row in reader:
            pid, code, reason = (nfc(row[k] or "") for k in ("id", "code", "reason"))
            if not (pid or code or reason):
                continue
            if not (pid and code and reason):
                raise SystemExit(f"{path}, line {reader.line_num}: id, code and reason are all required.")
            if codes is not None and code not in codes:
                raise SystemExit(f"{path}, line {reader.line_num}: unknown code '{code}'.")
            if (pid, code) in out:
                raise SystemExit(f"{path}, line {reader.line_num}: '{code}' is listed twice for {pid}.")
            out[(pid, code)] = reason
    return out
