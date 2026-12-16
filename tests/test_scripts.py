import unittest

from scripts.pdf_to_paco import quality_issues, split_sections


class ScriptTests(unittest.TestCase):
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
