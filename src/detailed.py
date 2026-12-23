"""
Detailed per-label output mode (``detailed_output: true``).

The model returns, per paper, a decision, borderline flag, evidence and
explanation for every label. This module holds the output contract, the JSON
schema, parsing/validation, the per-label evidence check and the verification
sheet. PACO's usual ``labels`` and ``evidence_lines`` are derived from it, so
evaluation is unchanged.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from .hallu_check import quote_in_source, source_variants
from .utils import trim_dedup_str_list

DECISIONS = ("present", "absent")

VERIFICATION_COLUMNS = [
    "id",
    "code",
    "llm_decision",
    "borderline",
    "evidence",
    "evidence_verbatim_ok",
    "explanation",
    "system",
    "notes",
    "feature_figure",
    "figure_evidence",
    "coder_a_decision",
    "coder_a_reason",
]


def code_labels(label_universe: List[str]) -> List[str]:
    return [x for x in label_universe if x != "n/a"]


# ---------- Prompting ----------


def build_contract(*, batch_size: int, label_universe: List[str]) -> str:
    codes = code_labels(label_universe)
    example = {
        "items": [
            {
                "id": "<ID_FROM_INPUT>",
                "system": "<name or one-line description of the digital system(s)>",
                "features": [
                    {"description": "<one documented feature>", "codes": ["<label>"]}
                ],
                "codes": {
                    "<label>": {
                        "decision": "present | absent",
                        "borderline": False,
                        "evidence": ["<VERBATIM_QUOTE_FROM_INPUT>"],
                        "explanation": "<1-2 sentences>",
                    }
                },
                "feature_figure": False,
                "figure_evidence": ["<VERBATIM_QUOTE_FROM_INPUT>"],
                "notes": "<optional>",
            }
        ]
    }
    count = (
        "The batch has 1 item, so \"items\" holds exactly 1 object."
        if batch_size <= 1
        else f"The batch has {batch_size} items, so \"items\" holds exactly {batch_size} objects."
    )
    return "\n".join(
        [
            "OUTPUT FORMAT",
            'Output only a single valid JSON object of the form {"items": [ ... ]} and nothing else '
            "(no markdown, no prose).",
            "Output exactly one object per id. Include every id exactly once (no missing / extra ids).",
            count,
            "Each object has this shape (placeholders only; copy the structure, not the content):",
            json.dumps(example, indent=2),
            "Rules:",
            '- "codes" must contain every label listed below as a key, and no other keys.',
            '- "decision" is "present" or "absent". "borderline" is true or false.',
            '- "evidence" holds verbatim quotes copied exactly from the input text. '
            "Give at least one for a present label and an empty list for an absent label.",
            '- "features[].codes" uses the same labels; a label appears there if and only if it is "present".',
            '- "feature_figure" is true if the text indicates that a figure shows features of the system, '
            "else false.",
            '- "figure_evidence" holds verbatim captions of, or references to, those figures. '
            "Give at least one if feature_figure is true and an empty list otherwise.",
            '- "notes" is optional; use null if there is nothing to add.',
            "- Copy each label verbatim; do not rephrase.",
            "Labels (use exactly these spellings):",
            *[f"- {x}" for x in codes],
        ]
    )


def strict_object(properties: Dict[str, Any]) -> Dict[str, Any]:
    """Object schema that satisfies OpenAI strict mode."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def build_response_format(label_universe: List[str]) -> Dict[str, Any]:
    codes = code_labels(label_universe)
    string = {"type": "string"}
    code = strict_object(
        {
            "decision": {"type": "string", "enum": list(DECISIONS)},
            "borderline": {"type": "boolean"},
            "evidence": {"type": "array", "items": string},
            "explanation": string,
        }
    )
    item = strict_object(
        {
            "id": string,
            "system": string,
            "features": {
                "type": "array",
                "items": strict_object(
                    {
                        "description": string,
                        "codes": {"type": "array", "items": {"type": "string", "enum": codes}},
                    }
                ),
            },
            "codes": strict_object({label: code for label in codes}),
            "feature_figure": {"type": "boolean"},
            "figure_evidence": {"type": "array", "items": string},
            "notes": {"type": ["string", "null"]},
        }
    )
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "detailed_labels",
            "schema": strict_object({"items": {"type": "array", "items": item}}),
            "strict": True,
        },
    }


# ---------- Parsing and validation (structural errors raise -> retry) ----------


def _extract_json(text: str) -> Any:
    s = text.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        starts = [i for i in (s.find("{"), s.find("[")) if i != -1]
        end = max(s.rfind("}"), s.rfind("]"))
        if not starts or end <= min(starts):
            raise
        return json.loads(s[min(starts) : end + 1])


def _normalize_item(item: Dict[str, Any], label_universe: List[str]) -> Dict[str, Any]:
    pid = str(item["id"]).strip()
    expected = code_labels(label_universe)

    codes = item.get("codes")
    if not isinstance(codes, dict):
        raise ValueError(f"id={pid}: 'codes' must be an object")
    missing = [x for x in expected if x not in codes]
    unknown = [x for x in codes if x not in expected]
    if missing or unknown:
        raise ValueError(f"id={pid}: label keys mismatch. missing={missing} unknown={unknown}")

    for label in expected:
        code = codes[label]
        if not isinstance(code, dict):
            raise ValueError(f"id={pid}: label '{label}' must be an object")
        if code.get("decision") not in DECISIONS:
            raise ValueError(f"id={pid}: label '{label}' has invalid decision {code.get('decision')!r}")
        if not isinstance(code.get("borderline"), bool):
            raise ValueError(f"id={pid}: label '{label}' borderline must be true or false")
        ev = code.get("evidence")
        if not isinstance(ev, list) or not all(isinstance(x, str) for x in ev):
            raise ValueError(f"id={pid}: label '{label}' evidence must be a list of strings")
        if not isinstance(code.get("explanation"), str):
            raise ValueError(f"id={pid}: label '{label}' explanation must be a string")

    features = item.get("features")
    if not isinstance(features, list) or not all(
        isinstance(f, dict) and isinstance(f.get("codes"), list) for f in features
    ):
        raise ValueError(f"id={pid}: 'features' must be a list of objects with a 'codes' list")

    if not isinstance(item.get("feature_figure"), bool):
        raise ValueError(f"id={pid}: 'feature_figure' must be true or false")
    figure_ev = item.get("figure_evidence")
    if not isinstance(figure_ev, list) or not all(isinstance(x, str) for x in figure_ev):
        raise ValueError(f"id={pid}: 'figure_evidence' must be a list of strings")

    out = dict(item)
    out["id"] = pid
    out["figure_evidence"] = trim_dedup_str_list(figure_ev)
    out["codes"] = {
        label: {**codes[label], "evidence": trim_dedup_str_list(codes[label]["evidence"])} for label in expected
    }

    labels = [x for x in expected if out["codes"][x]["decision"] == "present"]
    out["labels"] = labels or ["n/a"]
    out["evidence_lines"] = trim_dedup_str_list(
        [line for x in expected for line in out["codes"][x]["evidence"]]
    )
    return out


def parse_response(content: str, *, expected_ids: set, label_universe: List[str]) -> List[Dict[str, Any]]:
    parsed = _extract_json(content)
    if isinstance(parsed, dict) and "items" in parsed:
        parsed = parsed["items"]
    if not isinstance(parsed, list) or not all(isinstance(x, dict) and "id" in x for x in parsed):
        raise ValueError('Expected {"items": [...]} with an "id" in every object')

    returned = [str(x["id"]).strip() for x in parsed]
    if len(returned) != len(set(returned)):
        raise ValueError("Duplicate ids in model output")
    if set(returned) != expected_ids:
        raise ValueError(f"Response ids mismatch. expected={sorted(expected_ids)} got={sorted(set(returned))}")

    return [_normalize_item(x, label_universe) for x in parsed]


# ---------- Consistency warnings (logged, never retried) ----------


def consistency_warnings(predictions: List[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    for pred in predictions:
        pid = pred["id"]
        listed = {str(c) for f in pred["features"] for c in f["codes"]}
        for label in sorted(listed - set(pred["codes"])):
            out.append(f"[id={pid}] label '{label}' listed in features is not a known label")
        for label, code in pred["codes"].items():
            present = code["decision"] == "present"
            if label in listed and not present:
                out.append(f"[id={pid}] label '{label}' is listed in features but not present in codes")
            if present and label not in listed:
                out.append(f"[id={pid}] label '{label}' is present in codes but not listed in features")
            if present and not code["evidence"]:
                out.append(f"[id={pid}] label '{label}' is present but has no evidence")
            if not present and code["evidence"]:
                out.append(f"[id={pid}] label '{label}' is absent but has evidence")
        # .get: runs made before the figure flag do not have these fields
        figure, quotes = pred.get("feature_figure"), pred.get("figure_evidence")
        if figure and not quotes:
            out.append(f"[id={pid}] feature_figure is true but has no figure evidence")
        if figure is False and quotes:
            out.append(f"[id={pid}] feature_figure is false but has figure evidence")
    return out


# ---------- Per-label evidence check ----------


def _source_text(paper: Dict[str, Any]) -> tuple[str, bool]:
    """Return (text to check against, whether it was built from sections)."""
    text = paper.get("text") or ""
    if text.strip():
        return text, False
    sections = paper.get("sections") or {}
    return "\n".join(str(v) for v in sections.values() if v), bool(sections)


def check_evidence(
    predictions: List[Dict[str, Any]],
    papers: List[Dict[str, Any]],
    *,
    dehyphenate: bool,
) -> tuple[Dict[tuple, bool], List[str], List[str]]:
    """
    Check each label's evidence against that paper's text.

    Returns ({(id, label): ok}, mismatch lines, warnings). Predictions are not
    modified. A label without evidence counts as ok (there is nothing to flag).
    """
    by_id = {str(p["id"]): p for p in papers}
    ok: Dict[tuple, bool] = {}
    mismatches: List[str] = []
    warnings: List[str] = []

    for pred in predictions:
        pid = str(pred["id"])
        text, from_sections = _source_text(by_id.get(pid, {}))
        if not text.strip():
            warnings.append(f"[id={pid}] evidence check: no source text found; evidence marked unverified")
        elif from_sections:
            warnings.append(f"[id={pid}] evidence check: 'text' is empty; compared against joined sections")
        variants = source_variants(text, dehyphenate=dehyphenate)

        for label, code in pred["codes"].items():
            missing = [line for line in code["evidence"] if not quote_in_source(line, variants)]
            ok[(pid, label)] = not missing
            mismatches.extend(f"[id={pid}] [code={label}] hallucinated evidence: {line}" for line in missing)
        mismatches.extend(
            f"[id={pid}] [figure] hallucinated evidence: {line}"
            for line in pred.get("figure_evidence", [])
            if not quote_in_source(line, variants)
        )

    return ok, mismatches, warnings


# ---------- Verification sheet ----------


def _flag(value: bool) -> str:
    return "TRUE" if value else "FALSE"


def write_verification_sheet(
    path: Path,
    predictions: List[Dict[str, Any]],
    evidence_ok: Dict[tuple, bool],
) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=VERIFICATION_COLUMNS)
        writer.writeheader()
        for pred in predictions:
            figure = pred.get("feature_figure")
            for label, code in pred["codes"].items():
                writer.writerow(
                    {
                        "id": pred["id"],
                        "code": label,
                        "llm_decision": code["decision"],
                        "borderline": _flag(code["borderline"]),
                        "evidence": " || ".join(code["evidence"]),
                        "evidence_verbatim_ok": _flag(evidence_ok[(str(pred["id"]), label)]),
                        "explanation": code["explanation"],
                        "system": pred.get("system") or "",
                        "notes": pred.get("notes") or "",
                        "feature_figure": "" if figure is None else _flag(figure),
                        "figure_evidence": " || ".join(pred.get("figure_evidence", [])),
                        "coder_a_decision": "",
                        "coder_a_reason": "",
                    }
                )
