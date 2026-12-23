"""Tests for detailed output mode. No API calls are made."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import detailed, main as pipeline
from src.config import PipelineConfig
from src.llm_client import LLMClient

LABELS = ["Predict", "Recognize", "Support", "n/a"]
ROLES = ["Predict", "Recognize", "Support"]


def item(pid="p1", present=("Predict",), **overrides):
    roles = {
        label: {
            "decision": "present" if label in present else "absent",
            "borderline": False,
            "evidence": [f"{label} quote"] if label in present else [],
            "explanation": "Because.",
        }
        for label in ROLES
    }
    out = {
        "id": pid,
        "system": "A system",
        "features": [{"description": "f", "codes": list(present)}],
        "codes": roles,
        "feature_figure": False,
        "figure_evidence": [],
        "notes": None,
    }
    out.update(overrides)
    return out


def parse(*items, expected=("p1",)):
    return detailed.parse_response(
        json.dumps({"items": list(items)}), expected_ids=set(expected), label_universe=LABELS
    )


class ParsingTests(unittest.TestCase):
    def test_valid_response(self):
        [pred] = parse(item(present=("Predict", "Support")))
        self.assertEqual(pred["labels"], ["Predict", "Support"])
        self.assertEqual(pred["evidence_lines"], ["Predict quote", "Support quote"])
        self.assertEqual(pred["system"], "A system")
        self.assertEqual(detailed.consistency_warnings([pred]), [])

    def test_no_present_role_gives_na(self):
        [pred] = parse(item(present=()))
        self.assertEqual(pred["labels"], ["n/a"])
        self.assertEqual(pred["evidence_lines"], [])

    def assert_structural(self, content, message=""):
        with self.assertRaisesRegex(ValueError, message):
            detailed.parse_response(content, expected_ids={"p1"}, label_universe=LABELS)

    def test_invalid_json(self):
        self.assert_structural("not json")
        self.assert_structural('{"items": [')

    def test_missing_and_extra_id(self):
        self.assert_structural(json.dumps({"items": []}), "mismatch")
        self.assert_structural(json.dumps({"items": [item(), item("p2")]}), "mismatch")
        self.assert_structural(json.dumps({"items": [item(), item()]}), "Duplicate")

    def test_missing_and_unknown_role_key(self):
        missing = item()
        del missing["codes"]["Support"]
        self.assert_structural(json.dumps({"items": [missing]}), "label keys mismatch")
        unknown = item()
        unknown["codes"]["n/a"] = unknown["codes"]["Support"]
        self.assert_structural(json.dumps({"items": [unknown]}), "label keys mismatch")

    def test_invalid_decision_and_borderline(self):
        bad = item()
        bad["codes"]["Predict"]["decision"] = "maybe"
        self.assert_structural(json.dumps({"items": [bad]}), "invalid decision")
        bad = item()
        bad["codes"]["Predict"]["borderline"] = "false"
        self.assert_structural(json.dumps({"items": [bad]}), "borderline")


class WarningTests(unittest.TestCase):
    def warnings(self, raw):
        return "\n".join(detailed.consistency_warnings(parse(raw)))

    def test_function_role_not_present(self):
        raw = item(features=[{"description": "f", "codes": ["Predict", "Support"]}])
        self.assertIn("'Support' is listed in features but not present", self.warnings(raw))

    def test_present_role_not_in_functions(self):
        self.assertIn("present in codes but not listed", self.warnings(item(features=[])))

    def test_present_without_evidence(self):
        raw = item()
        raw["codes"]["Predict"]["evidence"] = []
        self.assertIn("'Predict' is present but has no evidence", self.warnings(raw))

    def test_absent_with_evidence(self):
        raw = item()
        raw["codes"]["Support"]["evidence"] = ["x"]
        self.assertIn("'Support' is absent but has evidence", self.warnings(raw))


class EvidenceTests(unittest.TestCase):
    def check(self, quote, paper, dehyphenate=False):
        raw = item()
        raw["codes"]["Predict"]["evidence"] = [quote]
        return detailed.check_evidence(parse(raw), [{"id": "p1", **paper}], dehyphenate=dehyphenate)

    def test_per_role_result_and_no_mutation(self):
        preds = parse(item(present=("Predict", "Support")))
        before = json.dumps(preds)
        ok, mismatches, _ = detailed.check_evidence(
            preds, [{"id": "p1", "text": "PREDICT\n  quote."}], dehyphenate=False
        )
        self.assertTrue(ok[("p1", "Predict")])
        self.assertFalse(ok[("p1", "Support")])
        self.assertEqual(mismatches, ["[id=p1] [code=Support] hallucinated evidence: Support quote"])
        self.assertEqual(json.dumps(preds), before)

    def test_dehyphenation(self):
        paper = {"text": "We recog-\nnise falls using self-\nreport data."}
        self.assertFalse(self.check("recognise falls", paper)[0][("p1", "Predict")])
        for quote in ("recognise falls", "self-report data"):
            self.assertTrue(self.check(quote, paper, dehyphenate=True)[0][("p1", "Predict")], quote)

    def test_trailing_periods_and_ellipses_are_ignored(self):
        paper = {"text": "The toy calms down (see Figure 2)."}
        for quote in ("toy calms down.", "toy calms down...", "toy calms down\u2026"):
            self.assertTrue(self.check(quote, paper)[0][("p1", "Predict")], quote)
        for quote in ("toy. calms down", "toy calms up.", "..."):
            self.assertFalse(self.check(quote, paper)[0][("p1", "Predict")], quote)

    def test_sections_only(self):
        paper = {"text": "", "sections": {"Intro": "It predicts", "Methods": "falls early."}}
        ok, _, warnings = self.check("predicts falls", paper)
        self.assertTrue(ok[("p1", "Predict")])
        self.assertIn("joined sections", warnings[0])

    def test_no_source_text_is_reported(self):
        ok, _, warnings = self.check("anything", {"text": ""})
        self.assertFalse(ok[("p1", "Predict")])
        self.assertIn("no source text", warnings[0])


class FigureTests(unittest.TestCase):
    def test_quotes_are_checked_and_missing_ones_warned(self):
        preds = parse(item(feature_figure=True, figure_evidence=["Fig. 1 Home screen", "Fig. 9 Made up"]))
        _, mismatches, _ = detailed.check_evidence(
            preds, [{"id": "p1", "text": "Predict quote. Fig. 1 Home screen"}], dehyphenate=False
        )
        self.assertEqual(mismatches, ["[id=p1] [figure] hallucinated evidence: Fig. 9 Made up"])
        warnings = detailed.consistency_warnings(parse(item(feature_figure=True)))
        self.assertIn("no figure evidence", "\n".join(warnings))

    def test_older_predictions_leave_the_columns_blank(self):
        preds = parse(item())
        del preds[0]["feature_figure"], preds[0]["figure_evidence"]
        ok = {("p1", r): True for r in ROLES}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "verification_sheet.csv"
            detailed.write_verification_sheet(path, preds, ok)
            with open(path, encoding="utf-8", newline="") as f:
                row = next(csv.DictReader(f))
        self.assertEqual((row["feature_figure"], row["figure_evidence"]), ("", ""))
        self.assertEqual(detailed.consistency_warnings(preds), [])


class SheetTests(unittest.TestCase):
    def test_layout(self):
        raw = item(notes="n")
        raw["codes"]["Predict"]["evidence"] = ["one, é", "two"]
        preds = parse(raw)
        ok = {("p1", r): r != "Predict" for r in ROLES}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "verification_sheet.csv"
            detailed.write_verification_sheet(path, preds, ok)
            with open(path, encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
        self.assertEqual(
            ",".join(rows[0]),
            "id,code,llm_decision,borderline,evidence,evidence_verbatim_ok,explanation,"
            "system,notes,feature_figure,figure_evidence,coder_a_decision,coder_a_reason",
        )
        self.assertEqual([r[1] for r in rows[1:]], ROLES)
        self.assertEqual(
            rows[1],
            ["p1", "Predict", "present", "FALSE", "one, é || two", "FALSE", "Because.", "A system", "n", "FALSE", "", "", ""],
        )


def fake_openai(replies, calls):
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            model="gpt-4o-fake",
            choices=[SimpleNamespace(message=SimpleNamespace(content=replies.pop(0)))],
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class PipelineTests(unittest.TestCase):
    """End-to-end runs with a fake OpenAI client."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        for d in ("data/text/t", "data/prompts", "data/labels", "data/validation", "configs"):
            (self.root / d).mkdir(parents=True)
        (self.root / "data/text/t/p1.json").write_text(json.dumps({"text": "Predict quote"}))
        (self.root / "data/prompts/p.txt").write_text("Code this.")
        (self.root / "data/labels/l.txt").write_text("\n".join(ROLES))

    def config(self, **extra):
        values = {
            "project_name": "x", "prompt_path": "p.txt", "text_dir": "t", "labels_txt_path": "l.txt",
            "llm": "gpt-4o", "batch_size": 1, "max_retries": 2, "allow_multilabel": True,
            "validation_mode": False, "detailed_output": True, "hallucination_check": True,
            "prompt_version": "v0.1", **extra,
        }
        path = self.root / "configs/c.yaml"
        path.write_text(json.dumps(values))
        return path

    def run_main(self, config, replies):
        calls = []

        def init_client(self_):
            return fake_openai(replies, calls)

        with mock.patch.object(LLMClient, "client", property(init_client)), \
             mock.patch.object(sys, "argv", ["run.py", str(config)]):
            pipeline.main()
        return calls

    def test_prediction_only_run_with_retry(self):
        calls = self.run_main(self.config(), ["garbage", json.dumps({"items": [item()]})])
        self.assertEqual(len(calls), 2)
        [saved] = (self.root / "outputs/x/results").glob("run_*/prompt.txt")
        system, user = saved.read_text().split("=== USER MESSAGE (prompt file + appended output contract) ===\n")
        self.assertIn("(none)", system)
        self.assertTrue(calls[0]["messages"][-1]["content"].startswith(user.rstrip("\n") + "\nINPUT"))
        self.assertNotIn("Predict quote", user)
        self.assertEqual(calls[0]["response_format"]["json_schema"]["name"], "detailed_labels")
        [run_dir] = (self.root / "outputs/x/results").glob("run_*")
        raw = json.loads((run_dir / "raw_output.jsonl").read_text())
        self.assertEqual(raw["labels"], ["Predict"])
        self.assertIn("codes", raw)
        for name in ("LLM_classification.csv", "verification_sheet.csv", "warnings.log", "hallucinations.log"):
            self.assertTrue((run_dir / name).exists(), name)
        meta = json.loads((run_dir / "run_metadata.json").read_text())
        self.assertEqual(meta["retry_count"], 1)
        self.assertEqual(meta["item_count"], 1)
        self.assertEqual(meta["returned_models"], ["gpt-4o-fake"])
        self.assertEqual(meta["prompt_version"], "v0.1")

    def test_evaluation_only_keeps_filled_sheet(self):
        self.run_main(self.config(), [json.dumps({"items": [item()]})])
        [run_dir] = (self.root / "outputs/x/results").glob("run_*")
        (run_dir / "verification_sheet.csv").write_text("filled by hand")
        (self.root / "data/validation/v.csv").write_text('id,A,B\np1,"[""Predict""]","[""Predict""]"\n')
        config = self.config(
            validation_mode=True,
            hand_coded_validation_path="v.csv",
            canonical_raw_path=str(run_dir / "raw_output.jsonl"),
        )
        self.assertEqual(self.run_main(config, []), [])
        self.assertEqual((run_dir / "verification_sheet.csv").read_text(), "filled by hand")
        self.assertEqual(len(list(run_dir.glob("run_metadata*.json"))), 2)
        history = (self.root / "outputs/x/results/run_history.csv").read_text().splitlines()
        self.assertIn("prompt_version", history[0].split(","))

    def test_detailed_requires_multilabel(self):
        with self.assertRaisesRegex(ValueError, "allow_multilabel"):
            PipelineConfig.from_yaml(self.config(allow_multilabel=False))

    def test_prediction_only_check_still_rejected_in_default_mode(self):
        with self.assertRaisesRegex(ValueError, "hallucination_check"):
            PipelineConfig.from_yaml(self.config(detailed_output=False))


class DefaultModeSchemaTests(unittest.TestCase):
    def assert_strict(self, schema):
        if schema.get("type") == "object":
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(schema["required"], list(schema["properties"]))
            for child in schema["properties"].values():
                self.assert_strict(child)
        elif schema.get("type") == "array":
            self.assert_strict(schema["items"])

    def test_schema_and_replies(self):
        obj = {"id": "p1", "labels": ["Predict"], "evidence_lines": ["q"]}
        for reply in (json.dumps({"items": [obj]}), json.dumps([obj])):
            client, calls = LLMClient("gpt-4o", 0.0, ""), []
            fake = fake_openai([reply], calls)
            with mock.patch.object(LLMClient, "client", property(lambda _: fake)):
                preds, prompt = client.classify_batch(
                    "Code this.", [{"id": "p1", "text": "q"}], allow_multilabel=True,
                    label_universe=LABELS, include_evidence_lines=True,
                )
            self.assertEqual(preds, [obj])
            self.assertIn('{"items": [ ... ]}', prompt)
            schema = calls[0]["response_format"]["json_schema"]["schema"]
            self.assertEqual(schema["type"], "object")
            self.assertEqual(
                list(schema["properties"]["items"]["items"]["properties"]), ["id", "labels", "evidence_lines"]
            )
            self.assert_strict(schema)
            self.assert_strict(detailed.build_response_format(LABELS)["json_schema"]["schema"])


class ContractTests(unittest.TestCase):
    def test_contract_names_no_codebook_content(self):
        contract = detailed.build_contract(batch_size=1, label_universe=["A", "B", "n/a"]).lower()
        for word in ("role", "function", "goal", "categor", "characteristic"):
            self.assertNotIn(word, contract)


class HistoryTests(unittest.TestCase):
    def test_columns_stay_aligned(self):
        from src.outputs import append_history_row

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run_history.csv"
            append_history_row(path, {"accuracy": 0.5, "timestamp": "a"})
            append_history_row(path, {"accuracy": 0.6, "prompt_version": "v1", "timestamp": "b"})
            append_history_row(path, {"accuracy": 0.7, "timestamp": "c"})
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual([r["timestamp"] for r in rows], ["a", "b", "c"])
        self.assertEqual([r["prompt_version"] for r in rows], ["", "v1", ""])

    def test_creates_missing_folder(self):
        from src.outputs import append_history_row

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new_project" / "results" / "run_history.csv"
            append_history_row(path, {"accuracy": 0.5, "timestamp": "a"})
            self.assertTrue(path.is_file())


class NoCodeCellTests(unittest.TestCase):
    def test_na_is_a_decision_and_empty_is_not_coded(self):
        from src.krippendorf_helper import compute_icr_alpha, load_rater_style_validation

        universe = ["Predict", "Support", "n/a"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raters.csv"
            path.write_text("id,coder_A\na,Predict\nb,n/a\nc,N/A\nd,\n", encoding="utf-8-sig")
            cells = load_rater_style_validation(path, universe)[0]["coder_A"]
            preds = [{"id": i, "labels": ["Predict" if i == "a" else "Support"]} for i in "abcd"]
            alpha = compute_icr_alpha(path, preds, universe)["krippendorff_alpha_coder_a_vs_llm"]
        self.assertEqual([cells["b"], cells["c"]], ["n/a", "n/a"])
        self.assertTrue(cells.isna()["d"])
        self.assertLess(alpha, 1.0)


if __name__ == "__main__":
    unittest.main()
