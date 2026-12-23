import unittest

import pandas as pd

from scripts.reliability_table import render, table


class ReliabilityTableTests(unittest.TestCase):
    def test_counts_alpha_and_missing_variation(self):
        comparison = pd.DataFrame(
            [
                ("p1", "Predict", "absent", "absent"),
                ("p2", "Predict", "absent", "absent"),
                ("p1", "Support", "present", "present"),
                ("p2", "Support", "absent", "absent"),
                ("p3", "Support", "", "present"),  # not coded
            ],
            columns=["id", "code", "coder_b_decision", "llm_decision"],
        )
        rows = table(comparison)
        self.assertEqual([r["code"] for r in rows], ["Support", "Predict"])
        self.assertEqual((rows[0]["agree"], rows[0]["n"], rows[0]["alpha"]), (2, 2, 1.0))
        self.assertIsNone(rows[1]["alpha"])
        text = render(rows, comparison)
        self.assertIn("Decisions in agreement: 4/4", text)
        self.assertIn("n/a (no variation)", text)


if __name__ == "__main__":
    unittest.main()
