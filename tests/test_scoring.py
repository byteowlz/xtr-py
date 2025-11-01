import json
import unittest
from types import SimpleNamespace

from metrics import precision_recall_metric


def make_gold(expected, schema):
    return SimpleNamespace(
        expected_json=json.dumps(expected),
        schema=json.dumps(schema),
    )


def make_pred(predicted):
    return SimpleNamespace(output_json=json.dumps(predicted))


class PrecisionRecallMetricTest(unittest.TestCase):
    def setUp(self):
        self.schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
            },
            "required": ["name", "age"],
            "additionalProperties": True,
        }
        self.gold = make_gold({"name": "Alice", "age": 30}, self.schema)

    def test_exact_match_scores_perfect(self):
        score = precision_recall_metric(self.gold, make_pred({"name": "Alice", "age": 30}))
        self.assertEqual(score, 1.0)

    def test_extra_fields_penalty_is_soft(self):
        score_extra = precision_recall_metric(
            self.gold,
            make_pred({"name": "Alice", "age": 30, "city": "NYC"}),
        )
        score_partial = precision_recall_metric(
            self.gold,
            make_pred({"name": "Alice"}),
        )

        self.assertGreater(score_extra, score_partial)
        self.assertGreater(score_extra, 0.9)
        self.assertLess(score_partial, 0.8)

    def test_schema_errors_still_award_partial_credit(self):
        score = precision_recall_metric(
            self.gold,
            make_pred({"name": 5, "age": 30}),
        )
        self.assertAlmostEqual(score, 0.16, places=2)


if __name__ == "__main__":
    unittest.main()

