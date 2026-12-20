#!/usr/bin/env python3
"""
Usage:
  python run.py configs/config.yaml

This runs the same pipeline as:
  python -m src.main configs/config.yaml

In detailed mode, if the config names a coding sheet
(hand_coded_validation_path), it then writes comparison.csv into the run folder
(see scripts/compare_codes.py).
"""
from scripts.compare_codes import compare_after_run
from src.main import main

if __name__ == "__main__":
    cfg, run_dir = main()
    if cfg.detailed_output and cfg.hand_coded_validation_path is not None:
        compare_after_run(cfg.hand_coded_validation_path, run_dir)
