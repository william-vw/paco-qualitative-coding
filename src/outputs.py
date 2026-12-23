"""Run-level records: config for logs/history, run metadata and run history."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from .config import PipelineConfig

# Keys added after the original schema. They are left out of logs and run history
# while at their defaults, so default-mode outputs do not change.
_OPTIONAL_KEYS = {"exclusions_path": None, "detailed_output": False, "prompt_version": "", "dehyphenate": False}


def config_for_outputs(cfg: PipelineConfig) -> Dict[str, Any]:
    return {
        k: v for k, v in asdict(cfg).items() if not (k in _OPTIONAL_KEYS and v == _OPTIONAL_KEYS[k])
    }


def append_history_row(path: Path, row: Dict[str, Any]) -> None:
    """
    Append one row to run_history.csv.

    If the row or the file has one of the optional columns and the headers
    differ, the file is rewritten with the union of columns so values stay
    aligned. Otherwise the row is appended as before.
    """
    # An evaluation-only run does not create the results folder of its project.
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        header = list(pd.read_csv(path, nrows=0).columns)
        if header != list(new.columns) and set(_OPTIONAL_KEYS) & (set(header) | set(new.columns)):
            old = pd.read_csv(path, dtype=str, keep_default_na=False)
            pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
            return
    new.to_csv(path, mode="a", header=not path.exists(), index=False)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_prompt(path: Path, *, model_role: str, task_prompt: str) -> None:
    """Save the instructions sent to the model, without any paper text."""
    path.write_text(
        "=== SYSTEM MESSAGE (model_role) ===\n"
        f"{model_role or '(none)'}\n\n"
        "=== USER MESSAGE (prompt file + appended output contract) ===\n"
        f"{task_prompt}\n",
        encoding="utf-8",
    )


def write_run_metadata(path: Path, *, cfg: PipelineConfig, ts: str, **facts: Any) -> None:
    metadata = {
        "timestamp": ts,
        "config": asdict(cfg),
        "prompt_version": cfg.prompt_version,
        "prompt_sha256": _sha256(cfg.prompt_path.read_bytes()),
        "model_role_sha256": _sha256(cfg.model_role.encode("utf-8")),
        "requested_model": cfg.llm,
        "temperature": cfg.temperature,
        **facts,
    }
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
