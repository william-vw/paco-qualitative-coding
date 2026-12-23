import unittest

from scripts.compare_verification import select, summary


def row(pid, llm, human, borderline="TRUE"):
    return {"id": pid, "code": "Support", "llm_decision": llm, "borderline": borderline,
            "coder_a_decision": human, "coder_a_reason": ""}


class CompareVerificationTests(unittest.TestCase):
    def test_only_verified_borderline_decisions_that_are_not_excluded(self):
        sheet = [
            row("p1", "absent", "Present"),
            row("p2", "present", "present"),
            row("p3", "present", "absent"),  # excluded
            row("p4", "present", ""),  # not verified
            row("p5", "present", "absent", borderline="FALSE"),
        ]
        coders, rows, left_out = select(sheet, {("p3", "Support"): "figure_only"})
        self.assertEqual([(r["id"], r["match"]) for r in rows], [("p1", "no"), ("p2", "yes")])
        self.assertEqual(left_out, {"excluded": 1, "not verified": 1, "unreadable": 0})
        text = summary(coders, rows)
        self.assertIn("| Support | 1/2 | 1 | 0 |", text)
        self.assertIn("1/2 (50%)", text)


if __name__ == "__main__":
    unittest.main()
