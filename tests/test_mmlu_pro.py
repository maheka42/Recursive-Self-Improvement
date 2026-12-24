import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from src.download_mmlu_pro import build_splits, normalize_record, stable_source_id, write_jsonl
from src import runner
from src.runner import extract_multiple_choice_answer, normalize_multiple_choice_answer
from src.validate_mmlu_pro import validate


def sample_rows(count=220):
    return [
        {
            "question": f"What is {index} + 1?",
            "options": [str(index), str(index + 1), str(index + 2), str(index + 3)],
            "answer": "B",
            "category": "math",
        }
        for index in range(count)
    ]


class MMLUProTests(unittest.TestCase):
    def test_multiple_choice_parser_handles_common_answer_formats(self):
        cases = {
            "The answer is (C).": "C",
            "Final answer: D": "D",
            "#### B": "B",
            r"\boxed{A}": "A",
            "After checking, the correct option is E.": "E",
            "I choose option J.": "J",
        }
        for response, expected in cases.items():
            with self.subTest(response=response):
                self.assertEqual(extract_multiple_choice_answer(response), expected)
        self.assertIsNone(extract_multiple_choice_answer("The answer is 42."))
        self.assertIsNone(extract_multiple_choice_answer(""))

    def test_runner_evaluates_multiple_choice_rows_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = write_jsonl(root / "mmlu.jsonl", [{
                "task_type": "multiple_choice",
                "question": "What is 1 + 1?",
                "options": ["1", "2", "3", "4"],
                "answer": "B",
            }])
            harness = root / "harness.txt"
            harness.write_text("Base harness", encoding="utf-8")
            output = root / "results.jsonl"
            observed = {}

            def mock_prediction(question, task_harness):
                observed["question"] = question
                observed["harness"] = task_harness
                return "The answer is (B)."

            with patch.object(runner, "get_prediction", side_effect=mock_prediction):
                accuracy = runner.evaluate(dataset, "MMLU_MOCK", harness, output, delay_seconds=0)

            row = json.loads(output.read_text(encoding="utf-8").strip())
            self.assertEqual(accuracy, 100)
            self.assertEqual(row["expected"], "B")
            self.assertEqual(row["predicted"], "B")
            self.assertTrue(row["correct"])
            self.assertIn("B. 2", observed["question"])
            self.assertIn("multiple-choice", observed["harness"])

    def test_answer_normalization_is_case_and_punctuation_insensitive(self):
        self.assertEqual(normalize_multiple_choice_answer(" (c). "), "C")
        self.assertIsNone(normalize_multiple_choice_answer("K"))
        self.assertIsNone(normalize_multiple_choice_answer("42"))

    def test_normalize_record_creates_stable_source_identity(self):
        row = normalize_record(sample_rows(1)[0])
        self.assertEqual(row["task_type"], "multiple_choice")
        self.assertEqual(row["answer"], "B")
        self.assertEqual(row["source_id"], stable_source_id("math", row["question"]))

    def test_build_splits_is_reproducible_and_disjoint(self):
        rows = sample_rows()
        search_a, heldout_a = build_splits(rows, seed=17, split_size=100)
        search_b, heldout_b = build_splits(rows, seed=17, split_size=100)
        self.assertEqual([r["source_id"] for r in search_a], [r["source_id"] for r in search_b])
        self.assertEqual([r["source_id"] for r in heldout_a], [r["source_id"] for r in heldout_b])
        self.assertEqual(len(search_a), 100)
        self.assertEqual(len(heldout_a), 100)
        self.assertFalse({r["source_id"] for r in search_a} & {r["source_id"] for r in heldout_a})

    def test_split_builder_rejects_insufficient_math_rows(self):
        with self.assertRaises(ValueError):
            build_splits(sample_rows(10), split_size=100)

    def test_validator_checks_counts_schema_and_no_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            search, heldout = build_splits(sample_rows(), split_size=5)
            search_file = write_jsonl(root / "search.jsonl", search)
            heldout_file = write_jsonl(root / "heldout.jsonl", heldout)
            result = validate(search_file, heldout_file, expected_count=5)
            self.assertEqual(result["search_count"], 5)
            self.assertTrue(result["valid"])

            overlapping_file = write_jsonl(root / "heldout_overlap.jsonl", search)
            with self.assertRaises(ValueError):
                validate(search_file, overlapping_file, expected_count=5)


if __name__ == "__main__":
    unittest.main()
