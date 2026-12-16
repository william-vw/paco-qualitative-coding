import tempfile
import unittest
from pathlib import Path

from src.loader import load_hand_coded_validation
from src.utils import parse_labels_cell

LABELS = ["Predict", "Support", "n/a"]


class LabelCellTests(unittest.TestCase):
    def test_accepted_forms(self):
        for cell in ("Predict,Support", " Predict , Support, ", '["Predict","Support"]'):
            self.assertEqual(parse_labels_cell(cell, True), ["Predict", "Support"], cell)
        self.assertEqual(parse_labels_cell("n/a", True), ["n/a"])
        self.assertEqual(parse_labels_cell("  ", True), [])

    def test_single_label_mode_rejects_a_list(self):
        with self.assertRaises(ValueError):
            parse_labels_cell("Predict, Support", False)

    def load(self, content):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.csv"
            path.write_text(content, encoding="utf-8")
            return load_hand_coded_validation(path, True, LABELS)

    def test_csv(self):
        self.assertEqual(self.load('id,labels\np1,"Predict, Support"\n')["labels"][0], ["Predict", "Support"])
        self.assertEqual(len(self.load("id,labels\n")), 0)

    def test_unquoted_list_is_rejected_not_shifted(self):
        with self.assertRaisesRegex(ValueError, "more cells than the header"):
            self.load("id,labels\np1,Predict,Support\n")


if __name__ == "__main__":
    unittest.main()
