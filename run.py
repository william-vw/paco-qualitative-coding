#!/usr/bin/env python3
"""
Usage:
  python run.py configs/config.yaml

This runs the same pipeline as:
  python -m src.main configs/config.yaml

In detailed mode, if the config names a coding sheet
(hand_coded_validation_path), it then writes comparison_<run folder>.csv into the
project folder, outputs/<project_name>/ (see scripts/compare_codes.py), and
prints and saves the per-code reliability table (see scripts/reliability_table.py).
"""
from scripts.compare_codes import compare_after_run
from scripts.reliability_table import report_after_run
from src.main import main

if __name__ == "__main__":
    cfg, run_dir = main()
    if cfg.detailed_output and cfg.hand_coded_validation_path is not None:
        # Not results_dir: an evaluation-only run reuses the run folder of another project.
        out_path = cfg.results_dir.parent / f"comparison_{run_dir.name}.csv"
        compare_after_run(cfg.hand_coded_validation_path, run_dir, out_path, cfg.exclusions_path)
        table_path = cfg.results_dir.parent / f"reliability_table_{run_dir.name}.csv"
        report_after_run(cfg.hand_coded_validation_path, run_dir, table_path, cfg.exclusions_path)
