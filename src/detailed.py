"""
Detailed per-label output mode (``detailed_output: true``).

The model returns, per paper, a decision, borderline flag, evidence and
explanation for every label. This module holds the output contract, the JSON
schema, parsing/validation, the per-role evidence check and the verification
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
    "role",
    "llm_decision",
    "borderline",
    "evidence",
    "evidence_verbatim_ok",
    "explanation",
    "system",
    "notes",
    "coder_a_decision",
    "coder_a_reason",
]


def role_labels(label_universe: List[str]) -> List[str]:
    return [x for x in label_universe if x != "n/a"]


# ---------- Prompting ----------


def build_contract(*, batch_size: int, label_universe: List[str]) -> str:
    roles = role_labels(label_universe)
    example = {
        "items": [
            {
                "id": "<ID_FROM_INPUT>",
                "system": "<name or one-line description of the digital system(s)>",
                "functions": [
                    {"function": "<documented function>", "goal": "<immediate purpose>", "roles": ["<label>"]}
                ],
                "roles": {
                    "<label>": {
                        "decision": "present | absent",
                        "borderline": False,
                        "evidence": ["<VERBATIM_QUOTE_FROM_INPUT>"],
                        "explanation": "<1-2 sentences>",
                    }
                },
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
            '- "roles" must contain every label listed below as a key, and no other keys.',
            '- "decision" is "present" or "absent". "borderline" is true or false.',
            '- "evidence" holds verbatim quotes copied exactly from the input text. '
            "Give at least one for a present role and an empty list for an absent role.",
            '- "functions[].roles" uses the same labels; a role appears there if and only if it is "present".',
            '- "notes" is optional; use null if there is nothing to add.',
            "- Copy each label verbatim; do not rephrase.",
            "Labels (use exactly these spellings):",
            *[f"- {x}" for x in roles],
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
    roles = role_labels(label_universe)
    string = {"type": "string"}
    role = strict_object(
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
            "functions": {
                "type": "array",
                "items": strict_object(
                    {
                        "function": string,
                        "goal": string,
                        "roles": {"type": "array", "items": {"type": "string", "enum": roles}},
                    }
                ),
            },
            "roles": strict_object({label: role for label in roles}),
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
    expected = role_labels(label_universe)

    roles = item.get("roles")
    if not isinstance(roles, dict):
        raise ValueError(f"id={pid}: 'roles' must be an object")
    missing = [x for x in expected if x not in roles]
    unknown = [x for x in roles if x not in expected]
    if missing or unknown:
        raise ValueError(f"id={pid}: role keys mismatch. missing={missing} unknown={unknown}")

    for label in expected:
        role = roles[label]
        if not isinstance(role, dict):
            raise ValueError(f"id={pid}: role '{label}' must be an object")
        if role.get("decision") not in DECISIONS:
            raise ValueError(f"id={pid}: role '{label}' has invalid decision {role.get('decision')!r}")
        if not isinstance(role.get("borderline"), bool):
            raise ValueError(f"id={pid}: role '{label}' borderline must be true or false")
        ev = role.get("evidence")
        if not isinstance(ev, list) or not all(isinstance(x, str) for x in ev):
            raise ValueError(f"id={pid}: role '{label}' evidence must be a list of strings")
        if not isinstance(role.get("explanation"), str):
            raise ValueError(f"id={pid}: role '{label}' explanation must be a string")

    functions = item.get("functions")
    if not isinstance(functions, list) or not all(
        isinstance(f, dict) and isinstance(f.get("roles"), list) for f in functions
    ):
        raise ValueError(f"id={pid}: 'functions' must be a list of objects with a 'roles' list")

    out = dict(item)
    out["id"] = pid
    out["roles"] = {
        label: {**roles[label], "evidence": trim_dedup_str_list(roles[label]["evidence"])} for label in expected
    }

    labels = [x for x in expected if out["roles"][x]["decision"] == "present"]
    out["labels"] = labels or ["n/a"]
    out["evidence_lines"] = trim_dedup_str_list(
        [line for x in expected for line in out["roles"][x]["evidence"]]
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
        listed = {str(r) for f in pred["functions"] for r in f["roles"]}
        for label in sorted(listed - set(pred["roles"])):
            out.append(f"[id={pid}] role '{label}' listed in functions is not a known label")
        for label, role in pred["roles"].items():
            present = role["decision"] == "present"
            if label in listed and not present:
                out.append(f"[id={pid}] role '{label}' is listed in functions but not present in roles")
            if present and label not in listed:
                out.append(f"[id={pid}] role '{label}' is present in roles but not listed in functions")
            if present and not role["evidence"]:
                out.append(f"[id={pid}] role '{label}' is present but has no evidence")
            if not present and role["evidence"]:
                out.append(f"[id={pid}] role '{label}' is absent but has evidence")
    return out


# ---------- Per-role evidence check ----------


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
    Check each role's evidence against that paper's text.

    Returns ({(id, label): ok}, mismatch lines, warnings). Predictions are not
    modified. A role without evidence counts as ok (there is nothing to flag).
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

        for label, role in pred["roles"].items():
            missing = [line for line in role["evidence"] if not quote_in_source(line, variants)]
            ok[(pid, label)] = not missing
            mismatches.extend(f"[id={pid}] [role={label}] hallucinated evidence: {line}" for line in missing)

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
            for label, role in pred["roles"].items():
                writer.writerow(
                    {
                        "id": pred["id"],
                        "role": label,
                        "llm_decision": role["decision"],
                        "borderline": _flag(role["borderline"]),
                        "evidence": " || ".join(role["evidence"]),
                        "evidence_verbatim_ok": _flag(evidence_ok[(str(pred["id"]), label)]),
                        "explanation": role["explanation"],
                        "system": pred.get("system") or "",
                        "notes": pred.get("notes") or "",
                        "coder_a_decision": "",
                        "coder_a_reason": "",
                    }
                )
