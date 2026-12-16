import tempfile
import unittest
from pathlib import Path

from scripts.make_validation_skeletons import write_skeletons
from src.krippendorf_helper import compute_icr_alpha
from src.main import _detect_icr_mode

SAMPLES = {"pilot": ["a, b"], "reliability": ["c"]}
PAPERS = {"a, b": ("a, b", "A, B"), "c": ("c", "C")}


class SkeletonTests(unittest.TestCase):
    def test_layout_evaluation_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot, reliability = write_skeletons(SAMPLES, PAPERS, Path(tmp), "x")
            self.assertEqual(pilot.read_text(encoding="utf-8-sig").splitlines(), ["id,title,coder_A", '"a, b","A, B",'])
            self.assertEqual(reliability.read_text(encoding="utf-8-sig").splitlines()[0], "id,title,coder_A_verified,coder_B")

            pilot.write_text('id,title,coder_A\n"a, b",Some title,"[""Predict""]"\n', encoding="utf-8-sig")
            self.assertTrue(_detect_icr_mode(pilot))
            metrics = compute_icr_alpha(pilot, [{"id": "a, b", "labels": ["Predict"]}], ["Predict", "n/a"])
            self.assertFalse([k for k in metrics if "title" in k])

            with self.assertRaises(SystemExit):
                write_skeletons(SAMPLES, PAPERS, Path(tmp), "x")


if __name__ == "__main__":
    unittest.main()
