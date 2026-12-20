import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from scripts.compare_codes import compare_after_run, main

MODEL_COLUMNS = [
    "id", "code", "llm_decision", "borderline", "evidence",
    "evidence_verbatim_ok", "explanation",
]


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


class CompareCodesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.sheet = self.run_dir / "sheet.csv"
        write_csv(
            self.run_dir / "verification_sheet.csv",
            MODEL_COLUMNS,
            [
                [pid, code, decision, "FALSE", "", "TRUE", "why"]
                for pid in ("P1", "P2")
                for code, decision in (("Support", "present"), ("Connect", "absent"))
            ],
        )

    def run_script(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main([str(self.sheet), str(self.run_dir), *extra])
        with open(self.run_dir / "comparison.csv", encoding="utf-8-sig", newline="") as f:
            return out.getvalue(), list(csv.DictReader(f))

    def test_decisions_are_side_by_side(self):
        write_csv(self.sheet, ["id", "coder_A"], [["P1", "Support, Connect"], ["P3", "n/a"]])
        out, rows = self.run_script()
        self.assertEqual(
            [(r["code"], r["coder_a_decision"], r["llm_decision"], r["match"]) for r in rows],
            [("Support", "present", "present", "yes"), ("Connect", "present", "absent", "no")],
        )
        self.assertIn("not coded by the model: P3", out)
        self.assertIn("P2", out)

    def test_two_coders_and_uncoded_cells(self):
        write_csv(
            self.sheet,
            ["id", "coder_A_verified", "coder_B"],
            [["P1", "Support", "n/a"], ["P2", "", ""]],
        )
        _, rows = self.run_script()
        self.assertEqual([r["match"] for r in rows], ["no", "yes", "", ""])
        self.assertEqual(rows[0]["coder_b_decision"], "absent")
        self.assertEqual(rows[2]["coder_a_verified_decision"], "")

    def test_existing_output_and_unknown_codes_are_refused(self):
        write_csv(self.sheet, ["id", "coder_A"], [["P1", "Support"]])
        self.run_script()
        with self.assertRaises(SystemExit):
            self.run_script()
        self.run_script("--force")
        write_csv(self.sheet, ["id", "coder_A"], [["P1", "Suport"]])
        with self.assertRaises(SystemExit):
            self.run_script("--force")

    def test_after_run_skips_without_failing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            compare_after_run(self.sheet, self.run_dir)  # no sheet
            write_csv(self.sheet, ["id", "coder_A"], [["P1", ""]])
            compare_after_run(self.sheet, self.run_dir)  # empty sheet
            self.assertFalse((self.run_dir / "comparison.csv").exists())
            write_csv(self.sheet, ["id", "coder_A"], [["P1", "Support"]])
            compare_after_run(self.sheet, self.run_dir)
            compare_after_run(self.sheet, self.run_dir)  # already there
        self.assertTrue((self.run_dir / "comparison.csv").exists())
        self.assertIn("already exists", out.getvalue())


if __name__ == "__main__":
    unittest.main()
