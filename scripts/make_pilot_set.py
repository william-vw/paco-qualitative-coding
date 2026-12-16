#!/usr/bin/env python3
"""
Draw the pilot and reliability samples with a recorded seed.

    python scripts/make_pilot_set.py

Copies all converted papers to data/text/precise_all/, the pilot papers to
data/text/precise_pilot/, and writes the ids and seed to data/precise_samples.json.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SEED = 2027
N_PILOT = 5
N_RELIABILITY = 15


def draw(ids: list[str], seed: int) -> tuple[list[str], list[str]]:
    """Return (pilot, reliability); the two never overlap."""
    if len(ids) < N_PILOT + N_RELIABILITY:
        raise ValueError(f"Need at least {N_PILOT + N_RELIABILITY} papers, found {len(ids)}")
    picked = random.Random(seed).sample(sorted(ids), N_PILOT + N_RELIABILITY)
    return sorted(picked[:N_PILOT]), sorted(picked[N_PILOT:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPO / "data/text/precise_converted")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    files = {p.stem: p for p in args.source.glob("*.json")}
    pilot, reliability = draw(list(files), args.seed)

    targets = {REPO / "data/text/precise_all": sorted(files), REPO / "data/text/precise_pilot": pilot}
    for folder, ids in targets.items():
        stale = sorted(p.name for p in folder.glob("*.json") if p.stem not in ids)
        if stale:  # PACO would code them along with the sample
            raise SystemExit(f"{folder} holds papers that do not belong there, remove them first: {stale}")
    for folder, ids in targets.items():
        folder.mkdir(parents=True, exist_ok=True)
        for pid in ids:
            shutil.copy2(files[pid], folder / f"{pid}.json")

    record = {"seed": args.seed, "n_papers": len(files), "pilot": pilot, "reliability": reliability}
    (REPO / "data/precise_samples.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
