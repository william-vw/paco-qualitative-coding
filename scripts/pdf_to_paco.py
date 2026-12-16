#!/usr/bin/env python3
"""
Convert a folder of PDFs into PACO input files (one JSON per paper).

    pip install -r scripts/requirements.txt
    python scripts/pdf_to_paco.py "<PDF folder>"

The extracted text is not corrected or summarised, so that verbatim evidence
checks stay valid. Line-break hyphenation is left in (see `dehyphenate`).
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

_NAMES = (
    "abstract|introduction|background|related works?|literature review|materials and methods|"
    "methods?|methodology|study design|system (?:design|architecture|overview|description)|design|"
    "implementation|evaluation|results(?: and discussion)?|findings|discussion|limitations|"
    "conclusions?(?: and future work)?|future work|acknowledge?ments?|references"
)
# A heading is a line on its own: a known section name (optionally numbered), or
# a top-level numbered title such as "3 Proposed Framework" / "IV. RESULTS".
_NAMED = re.compile(rf"^\s*(?:(?:\d{{1,2}}(?:\.\d{{1,2}})*|[IVX]{{1,4}})\.?\s+)?(?:{_NAMES})\s*:?\s*$", re.I)
_NUMBERED = re.compile(r"^\s*(?:(?:[1-9]|1[0-5])\.?|[IVX]{1,4}\.)\s+[A-Z][A-Za-z ,:&/()-]{2,60}$")


def is_heading(line: str) -> bool:
    return bool(_NAMED.match(line) or (_NUMBERED.match(line) and not line.rstrip().endswith((",", "-"))))


def split_sections(text: str) -> dict[str, str]:
    """Split at heading lines. Empty dict if no heading is found."""
    sections: dict[str, str] = {}
    name, body, found = "Front matter", [], False

    def flush() -> None:
        content = "\n".join(body).strip()
        if not content and name == "Front matter":
            return
        key, n = name, 2
        while key in sections:
            key, n = f"{name} ({n})", n + 1
        sections[key] = content

    for line in text.split("\n"):
        if is_heading(line):
            flush()
            name, body, found = line.strip(), [], True
        else:
            body.append(line)
    flush()
    return sections if found else {}


def quality_issues(text: str, sections: dict[str, str], pages: int) -> list[str]:
    issues = []
    chars = len(text.strip())
    if chars < 3000 or chars < 800 * max(pages, 1):
        issues.append(f"very little text ({chars} characters, {pages} pages)")
    bad = sum(
        1 for c in text if c == "�" or (unicodedata.category(c) in {"Cc", "Co", "Cn"} and c not in "\n\r\t")
    )
    bad += 6 * text.count("(cid:")
    words = text.split()
    if chars and (bad / chars > 0.005 or (words and sum(map(len, words)) / len(words) > 12)):
        issues.append("garbled characters or missing spaces")
    # Lost spaces often affect only some paragraphs, so the average above misses them.
    glued = sum(1 for w in words if len(w) > 20 and not re.search(r"[/.@_:\-\u2013\u2014]", w))
    if words and glued / len(words) > 0.005:
        issues.append(f"words run together ({glued} very long tokens)")
    if not sections:
        issues.append("no headings found")
    return issues


def extract_text(pdf: Path) -> tuple[str, int]:
    from pypdf import PdfReader  # imported here so the rest works without it

    reader = PdfReader(pdf)
    return "\n".join(page.extract_text() or "" for page in reader.pages), len(reader.pages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf_dir", type=Path)
    parser.add_argument("--out", type=Path, default=REPO / "data/text/precise_converted")
    args = parser.parse_args()

    pdfs = sorted(p for p in args.pdf_dir.iterdir() if p.suffix.lower() == ".pdf")
    if not pdfs:
        raise SystemExit(f"No PDFs found in {args.pdf_dir}")
    args.out.mkdir(parents=True, exist_ok=True)

    report = []
    for pdf in pdfs:
        try:
            text, pages = extract_text(pdf)
        except ImportError:
            raise SystemExit("pypdf is missing: pip install -r scripts/requirements.txt")
        except Exception as e:  # keep going; report the broken file
            report.append(f"{pdf.name}: could not be read ({e}); no JSON written")
            continue
        sections = split_sections(text)
        record = {"id": pdf.stem, "title": pdf.stem, "text": text, "sections": sections}
        # errors="replace": a few PDFs yield lone surrogates that UTF-8 cannot store
        (args.out / f"{pdf.stem}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8", errors="replace"
        )
        issues = quality_issues(text, sections, pages)
        if issues:
            report.append(f"{pdf.name}: {'; '.join(issues)}")

    print(f"Processed {len(pdfs)} PDFs into {args.out}")
    print(f"Check these by hand ({len(report)}):" if report else "No extraction problems detected.")
    for line in report:
        print(f"  {line}")


if __name__ == "__main__":
    main()
