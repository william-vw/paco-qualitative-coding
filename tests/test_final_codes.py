import unittest

from scripts.final_codes import final_rows, it_table, wide


class FinalCodesTests(unittest.TestCase):
    def test_verification_overrides_the_llm(self):
        sheet = [
            {"id": "p1", "code": code, "llm_decision": llm, "borderline": "", "coder_a_decision": human}
            for code, llm, human in (("Support", "absent", "Present"), ("Connect", "present", ""))
        ]
        rows = final_rows(sheet)
        self.assertEqual([(r["final_decision"], r["source"]) for r in rows],
                         [("present", "coder_a"), ("present", "llm")])
        self.assertEqual(wide(rows, {"p1": ("A (2020)", "A title")}), [{"Study Citation": "A (2020)", "Title": "A title", "S": "x", "C": "x"}])
        with self.assertRaises(SystemExit):
            wide(rows, {})
        sheet[0]["coder_a_decision"] = "maybe"
        with self.assertRaises(SystemExit):
            final_rows(sheet)

    def test_form_of_it_has_one_row_per_paper_and_form(self):
        rows = [{"id": "p1", "code": c, "final_decision": "present"} for c in ("Immersive", "Conversational")]
        citations = {"p1": ("A et al. (2020)", "A title")}
        table = it_table(rows, citations)
        self.assertEqual([r["Form of IT"] for r in table], ["Immersive", "Conversational"])
        self.assertEqual((table[0]["Study Citation #"], table[0]["Title"]), ("(A et al., 2020)", "A title"))


if __name__ == "__main__":
    unittest.main()
