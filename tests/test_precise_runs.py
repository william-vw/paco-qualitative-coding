"""One valid sample response for each PRECISE labels file. No API calls."""

import json
import unittest
from pathlib import Path

from src import detailed
from src.config import PipelineConfig

REPO = Path(__file__).resolve().parent.parent


def sample(labels, present):
    return {
        "items": [
            {
                "id": "p1",
                "system": "A smartphone app with a chatbot",
                "features": [{"description": "A chatbot talks the user through breathing", "codes": present}],
                "codes": {
                    label: {
                        "decision": "present" if label in present else "absent",
                        "borderline": False,
                        "evidence": ["the app chats with users"] if label in present else [],
                        "explanation": "Because.",
                    }
                    for label in labels
                    if label != "n/a"
                },
                "feature_figure": False,
                "figure_evidence": [],
                "notes": None,
            }
        ]
    }


class PreciseRunTests(unittest.TestCase):
    def check(self, config, expected_codes, present):
        cfg = PipelineConfig.from_yaml(REPO / "configs" / config)
        self.assertEqual(cfg.labels, expected_codes + ["n/a"])
        [pred] = detailed.parse_response(
            json.dumps(sample(cfg.labels, present)), expected_ids={"p1"}, label_universe=cfg.labels
        )
        self.assertEqual(pred["labels"], present)
        self.assertEqual(detailed.consistency_warnings([pred]), [])
        schema = detailed.build_response_format(cfg.labels)["json_schema"]["schema"]
        self.assertEqual(list(schema["properties"]["items"]["items"]["properties"]["codes"]["properties"]), expected_codes)

    def test_roles(self):
        self.check(
            "precise_roles_pilot.yaml",
            ["Predict", "Recognize", "Evaluate", "Connect", "Instruct", "Support", "Engage"],
            ["Instruct", "Support"],
        )

    def test_form_of_it(self):
        self.check(
            "precise_itform_pilot.yaml",
            ["Mobile", "Conventional", "Immersive", "AI", "Conversational", "Game"],
            ["Mobile", "Conversational"],
        )


if __name__ == "__main__":
    unittest.main()
