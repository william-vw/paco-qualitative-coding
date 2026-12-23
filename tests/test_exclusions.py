import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.compare_codes import compare
from scripts.reliability_table import table
from src.exclusions import load_exclusions
from src.krippendorf_helper import compute_icr_alpha


class ExclusionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_bad_files_are_refused(self):
        for text in (
            "id,code\np1,Support\n",
            "id,code,reason\np1,Suport,figure_only\n",
            "id,code,reason\np1,Support,\n",
            "id,code,reason\np1,Support,a\np1,Support,b\n",
        ):
            with self.assertRaises(SystemExit):
                load_exclusions(self.write("x.csv", text), {"Support"})
        with self.assertRaises(SystemExit):
            load_exclusions(self.dir / "absent.csv")

    def test_excluded_decision_leaves_comparison_and_table(self):
        model = [
            {"id": pid, "code": "Support", "llm_decision": llm, "borderline": "", "evidence": "",
             "evidence_verbatim_ok": "", "explanation": ""}
            for pid, llm in (("p1", "absent"), ("p2", "present"), ("p3", "absent"))
        ]
        sheet = {"p1": {"B": {"Support"}}, "p2": {"B": {"Support"}}, "p3": {"B": set()}}
        columns, rows = compare(["B"], sheet, model, {("p1", "Support"): "figure_only"})
        self.assertEqual([(r["match"], r["excluded"]) for r in rows],
                         [("", "figure_only"), ("yes", ""), ("yes", "")])
        row = table(pd.DataFrame(rows, columns=columns))[0]
        self.assertEqual((row["agree"], row["n"], row["excluded"], row["alpha"]), (2, 2, 1, 1.0))

    def test_excluded_decision_leaves_run_alphas(self):
        sheet = self.write("sheet.csv", 'id,coder_B\np1,"Support,Connect"\np2,Support\np3,n/a\n')
        predictions = [
            {"id": "p1", "labels": ["Connect"]},
            {"id": "p2", "labels": ["Support"]},
            {"id": "p3", "labels": ["n/a"]},
        ]
        universe = ["Support", "Connect", "n/a"]
        before = compute_icr_alpha(sheet, predictions, universe)
        after = compute_icr_alpha(sheet, predictions, universe, {("p1", "Support"): "figure_only"})
        for key in (
            "krippendorff_alpha_overall",
            "krippendorff_alpha_jaccard_overall",
            "krippendorff_alpha_binary_overall_macro",
        ):
            self.assertLess(before[key], 1.0)
            self.assertAlmostEqual(after[key], 1.0)


if __name__ == "__main__":
    unittest.main()
