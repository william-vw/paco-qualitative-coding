import unittest

from scripts.make_pilot_set import draw
from scripts.pdf_to_paco import quality_issues, split_sections


class ScriptTests(unittest.TestCase):
    def test_draw_is_seeded_and_disjoint(self):
        ids = [f"p{i:02d}" for i in range(51)]
        pilot, reliability = draw(ids, 7)
        self.assertEqual((pilot, reliability), draw(list(reversed(ids)), 7))
        self.assertEqual((len(pilot), len(reliability)), (5, 15))
        self.assertFalse(set(pilot) & set(reliability))

    def test_split_keeps_text_verbatim(self):
        text = "Title\nAbstract\nWe pre-\ndict.\n2. Methods\nDone."
        sections = split_sections(text)
        self.assertEqual(list(sections), ["Front matter", "Abstract", "2. Methods"])
        self.assertEqual(sections["Abstract"], "We pre-\ndict.")

    def test_no_headings_is_reported(self):
        self.assertEqual(split_sections("just text"), {})
        self.assertIn("no headings found", quality_issues("just text", {}, 1))

    def test_glued_words_are_reported(self):
        text = "word " * 2000 + "emotiondysregulationmayleadtodisorders " * 20
        self.assertIn("words run together", " ".join(quality_issues(text, {"a": "b"}, 1)))


if __name__ == "__main__":
    unittest.main()
