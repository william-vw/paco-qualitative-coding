import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from scripts.compare_runs import main


def write_run(path, rows):
    path.mkdir(parents=True)
    with open(path / "verification_sheet.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "code", "llm_decision", "borderline"])
        writer.writerows(rows)


class CompareRunsTests(unittest.TestCase):
    def test_joins_by_paper_and_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp).resolve() / "project" / "results"
            write_run(results / "run_1", [["p1", "Support", "absent", "TRUE"], ["p2", "Support", "present", "FALSE"]])
            write_run(results / "run_2", [["p1", "Support", "present", "FALSE"]])
            out = io.StringIO()
            args = [str(results / "run_1"), str(results / "run_2")]
            with contextlib.redirect_stdout(out):
                main(args)
            with open(results.parent / "runs_run_1_vs_run_2.csv", encoding="utf-8-sig", newline="") as f:
                [row] = csv.DictReader(f)
            with self.assertRaises(SystemExit):  # no silent overwrite
                main(args)
        self.assertEqual((row["a_decision"], row["b_decision"], row["match"]), ("absent", "present", "no"))
        self.assertEqual((row["a_borderline"], row["a_feature_figure"]), ("TRUE", ""))
        self.assertIn("only in the first run", out.getvalue())
        self.assertIn("Decisions in agreement: 0/1", out.getvalue())


if __name__ == "__main__":
    unittest.main()
