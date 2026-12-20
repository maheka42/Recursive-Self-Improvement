import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import diagnosis_agent, evaluate_candidate, failure_logger, reviser, runner, runner_q16
from src.clean_dataset import build_clean_datasets, read_jsonl, replay_clean_baseline
from src import clean_experiment
from src.clean_experiment import run_clean_replay
from src.experiment_loop import run_experiment


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def result_rows(total, correct_count):
    return [
        {
            "question_id": index,
            "expected": 1,
            "predicted": 1 if index <= correct_count else 0,
            "correct": index <= correct_count,
            "error": None,
        }
        for index in range(1, total + 1)
    ]


def experiment_inputs(root):
    screen = write_jsonl(root / "screen.jsonl", [{"question": f"s{index}"} for index in range(7)])
    search = write_jsonl(root / "search.jsonl", [{"question": f"q{index}"} for index in range(30)])
    heldout = write_jsonl(root / "heldout.jsonl", [{"question": f"h{index}"} for index in range(30)])
    baseline_search = write_jsonl(root / "baseline_search.jsonl", result_rows(30, 28))
    baseline_heldout = write_jsonl(root / "baseline_heldout.jsonl", result_rows(30, 29))
    active = root / "harness.txt"
    candidate = root / "harness_candidate.txt"
    active.write_text("active", encoding="utf-8")
    candidate.write_text("candidate", encoding="utf-8")
    return {
        "screening_file": screen,
        "search_file": search,
        "heldout_file": heldout,
        "baseline_search_file": baseline_search,
        "baseline_heldout_file": baseline_heldout,
        "active_harness_file": active,
        "candidate_harness_file": candidate,
        "log_dir": root / "logs",
    }


class OfflineHarnessTests(unittest.TestCase):
    def test_clean_dataset_integrity_exclusions_and_no_overlap(self):
        project = Path(__file__).resolve().parents[1]
        originals = [project / "data/search.jsonl", project / "data/heldout.jsonl"]
        original_bytes = {path: path.read_bytes() for path in originals}
        manifest_path = project / "data/clean_exclusions.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        counts = build_clean_datasets()
        clean_search = read_jsonl(project / "data/search_clean.jsonl")
        clean_heldout = read_jsonl(project / "data/heldout_clean.jsonl")
        screening = read_jsonl(project / "data/search_clean_screening.jsonl")
        search_questions = {" ".join(row["question"].split()).casefold() for row in clean_search}
        heldout_questions = {" ".join(row["question"].split()).casefold() for row in clean_heldout}
        self.assertEqual(counts["search_included"], 28)
        self.assertEqual(counts["search_excluded"], 2)
        self.assertEqual(counts["heldout_included"], 29)
        self.assertEqual(counts["heldout_excluded"], 1)
        self.assertEqual(len(screening), 7)
        self.assertFalse(search_questions & heldout_questions)
        self.assertEqual(
            {(row["dataset"], row["question_id"]) for row in manifest["exclusions"]},
            {("search", 7), ("search", 16), ("heldout", 25)},
        )
        allowed_classes = {
            "model_api_failure", "answer_extraction_or_parsing",
            "ambiguous_question_wording", "potentially_incorrect_expected_answer",
            "genuine_reasoning_failure",
        }
        for item in manifest["failure_assessment"]:
            self.assertTrue(set(item["classification"]).issubset(allowed_classes))
        self.assertEqual(original_bytes, {path: path.read_bytes() for path in originals})

    def test_clean_baseline_replay_uses_only_saved_predictions(self):
        project = Path(__file__).resolve().parents[1]
        build_clean_datasets()
        with tempfile.TemporaryDirectory(dir=project) as temp_dir:
            output = Path(temp_dir) / "replay.jsonl"
            rows = replay_clean_baseline(
                project / "data/search_clean.jsonl",
                project / "logs/search_baseline.jsonl",
                output,
            )
            self.assertEqual(len(rows), 28)
            self.assertEqual(sum(bool(row["correct"]) for row in rows), 28)
            self.assertTrue(all(row["predicted_text"] is None for row in rows))

    def test_clean_loop_offline_replay_stops_at_nonimproving_search(self):
        summary = run_clean_replay()
        self.assertEqual(summary["mode"], "offline_cached_prediction_replay")
        self.assertFalse(summary["candidate_prompt_evaluated"])
        self.assertEqual(summary["search_baseline"], {"correct": 28, "total": 28})
        self.assertEqual(summary["heldout_baseline"], {"correct": 29, "total": 29})
        self.assertEqual(summary["rounds"][0]["status"], "REJECTED")
        self.assertEqual(summary["rounds"][0]["search_candidate_correct"], 28)
        self.assertIsNone(summary["rounds"][0]["heldout_candidate_correct"])

    def test_clean_live_entrypoint_passes_candidate_and_fail_fast_without_network(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            harness_dir = root / "harness"
            log_dir = root / "logs"
            output_dir = log_dir / "clean_experiments"
            data_dir.mkdir()
            harness_dir.mkdir()
            (log_dir / "clean_experiments").mkdir(parents=True)
            for name, count in (
                ("search_clean.jsonl", 2),
                ("heldout_clean.jsonl", 2),
                ("search_clean_screening.jsonl", 7),
            ):
                write_jsonl(data_dir / name, [{"question": f"{name}-{index}"} for index in range(count)])
            candidate = harness_dir / "harness_candidate.txt"
            active = harness_dir / "harness.txt"
            candidate.write_text("candidate prompt", encoding="utf-8")
            active.write_text("active prompt", encoding="utf-8")
            write_jsonl(output_dir / "search_active_baseline_replay.jsonl", result_rows(2, 2))
            write_jsonl(output_dir / "heldout_active_baseline_replay.jsonl", result_rows(2, 2))
            observed = {}

            def mocked_evaluate(dataset, run_name, harness_path, output_path, **kwargs):
                observed.update({
                    "dataset": Path(dataset),
                    "run_name": run_name,
                    "harness_path": Path(harness_path),
                    "kwargs": kwargs,
                })
                write_jsonl(output_path, [{
                    "question_id": 1,
                    "expected": 1,
                    "predicted": None,
                    "correct": False,
                    "error": "mock API error",
                }])

            def mocked_run_experiment(**kwargs):
                kwargs["evaluate_fn"](
                    kwargs["screening_file"],
                    "ROUND_1_SCREENING",
                    kwargs["candidate_harness_file"],
                    output_dir / "round1_livecheck_screening.jsonl",
                )
                return [{
                    "run_id": "livecheck",
                    "status": "INTERRUPTED",
                    "screening_correct": None,
                    "screening_total": 7,
                    "screening_passed": False,
                    "accepted": False,
                    "promoted": False,
                }]

            with (
                patch.object(clean_experiment, "DATA_DIR", data_dir),
                patch.object(clean_experiment, "HARNESS_DIR", harness_dir),
                patch.object(clean_experiment, "LOG_DIR", log_dir),
                patch.object(clean_experiment, "evaluate", side_effect=mocked_evaluate),
                patch.object(clean_experiment, "run_experiment", side_effect=mocked_run_experiment),
            ):
                summary = clean_experiment.run_clean_live(delay_seconds=0)

            self.assertEqual(observed["harness_path"], candidate)
            self.assertEqual(observed["kwargs"], {
                "delay_seconds": 0,
                "stop_on_api_error": True,
                "max_retries": 0,
            })
            self.assertEqual(summary["status"], "INTERRUPTED")
            self.assertEqual(summary["actual_api_requests_total"], 1)
            self.assertEqual(active.read_text(encoding="utf-8"), "active prompt")

    def test_answer_extraction_handles_currency_thousands_and_gsm_marker(self):
        self.assertEqual(runner.extract_answer("Work\n#### $1,234.50"), "1234.50")
        self.assertEqual(runner.extract_answer("Final answer: -$12"), "-12")
        self.assertEqual(runner.normalize_answer("$1,234.50"), 1234.5)
        self.assertIsNone(runner.extract_answer("The yearly rate is 10%, so the monthly rate is 0.8%."))

    def test_saved_q3_records_distinguish_complete_and_truncated_answers(self):
        complete_response = "After two years the total is \\n+3,865.03.\n\n#### 3865.03"
        truncated_response = "The yearly rate is 10%. Future value = 100\;\\frac{(1+r)^{n}-1}{r}=100\\"
        self.assertEqual(runner.extract_answer(complete_response), "3865.03")
        self.assertIsNone(runner.extract_answer(truncated_response))

    def test_length_finished_response_is_incomplete_and_logs_partial_text(self):
        partial = "The yearly rate is 10%. Future value = 100"
        completion = SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(content=partial),
            )]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: completion)
            )
        )
        with patch.object(runner, "get_client", return_value=client):
            with self.assertRaises(runner.IncompleteModelResponseError):
                runner.get_prediction("Q3", "mock harness")

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = write_jsonl(root / "q3.jsonl", [
                {"question": "Q3", "answer": "#### 3982"},
            ])
            harness = root / "harness.txt"
            harness.write_text("mock harness", encoding="utf-8")
            output = root / "results.jsonl"
            incomplete = runner.IncompleteModelResponseError(partial, "length")
            with patch.object(runner, "get_prediction", side_effect=incomplete):
                runner.evaluate(dataset, "Q3_TRUNCATED", harness, output, delay_seconds=0)
            row = json.loads(output.read_text(encoding="utf-8").strip())
            self.assertEqual(row["predicted_text"], partial)
            self.assertEqual(row["finish_reason"], "length")
            self.assertIsNone(row["predicted"])
            self.assertIn("incomplete", row["error"])

    def test_evaluate_logs_success_and_api_error_without_network(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = write_jsonl(root / "input.jsonl", [
                {"question": "first", "answer": "#### 2"},
                {"question": "second", "answer": "#### 3"},
            ])
            harness = root / "harness.txt"
            harness.write_text("mock harness", encoding="utf-8")
            output = root / "results.jsonl"
            with patch.object(runner, "get_prediction", side_effect=["#### 2", RuntimeError("offline mock")]):
                accuracy = runner.evaluate(dataset, "MOCK", harness, output, delay_seconds=0)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(accuracy, 50)
            self.assertTrue(rows[0]["correct"])
            self.assertEqual(rows[1]["error"], "offline mock")
            self.assertIsNone(rows[1]["predicted"])

    def test_acceptance_requires_search_gain_and_heldout_nonregression(self):
        self.assertTrue(evaluate_candidate.accepts_candidate(80, 81, 80, 80))
        self.assertFalse(evaluate_candidate.accepts_candidate(80, 80, 80, 90))
        self.assertFalse(evaluate_candidate.accepts_candidate(80, 81, 80, 79))

    def test_promotion_boundary_rejects_unaccepted_scores(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            active = root / "active.txt"
            candidate = root / "candidate.txt"
            active.write_text("original", encoding="utf-8")
            candidate.write_text("candidate", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate_candidate.promote_candidate({"accepted": False}, candidate, active)
            self.assertEqual(active.read_text(encoding="utf-8"), "original")
            evaluate_candidate.promote_candidate({"accepted": True}, candidate, active)
            self.assertEqual(active.read_text(encoding="utf-8"), "candidate")

    def test_experiment_loop_promotes_only_when_full_policy_accepts(self):
        scenarios = [
            {"screen_correct": 7, "search_correct": 29, "heldout_correct": 29,
             "status": "ACCEPTED", "calls": ["SCREENING", "SEARCH", "HELDOUT"], "promoted": True},
            {"screen_correct": 7, "search_correct": 28, "heldout_correct": 29,
             "status": "REJECTED", "calls": ["SCREENING", "SEARCH"], "promoted": False},
            {"screen_correct": 7, "search_correct": 29, "heldout_correct": 28,
             "status": "REJECTED", "calls": ["SCREENING", "SEARCH", "HELDOUT"], "promoted": False},
        ]
        for scenario in scenarios:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                inputs = experiment_inputs(root)
                passed_harnesses = []
                calls = []

                def mock_evaluate(dataset, run_name, harness_path, output_path):
                    passed_harnesses.append(Path(harness_path).resolve())
                    if "SCREENING" in run_name:
                        calls.append("SCREENING")
                        rows = result_rows(7, scenario["screen_correct"])
                    elif "SEARCH_CANDIDATE" in run_name:
                        calls.append("SEARCH")
                        rows = result_rows(30, scenario["search_correct"])
                    else:
                        calls.append("HELDOUT")
                        rows = result_rows(30, scenario["heldout_correct"])
                    write_jsonl(output_path, rows)

                reports = run_experiment(
                    rounds=1,
                    evaluate_fn=mock_evaluate,
                    **inputs,
                )
                self.assertEqual(reports[0]["status"], scenario["status"])
                self.assertEqual(reports[0]["promoted"], scenario["promoted"])
                self.assertEqual(calls, scenario["calls"])
                self.assertEqual(passed_harnesses, [inputs["candidate_harness_file"].resolve()] * len(calls))
                expected_active = "candidate" if scenario["promoted"] else "active"
                self.assertEqual(inputs["active_harness_file"].read_text(encoding="utf-8"), expected_active)

    def test_six_of_seven_rejects_without_search(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            inputs = experiment_inputs(root)
            calls = []

            def mock_evaluate(dataset, run_name, harness_path, output_path):
                calls.append(run_name)
                write_jsonl(output_path, result_rows(7, 6))

            report = run_experiment(
                rounds=1,
                evaluate_fn=mock_evaluate,
                **inputs,
            )
            self.assertEqual(calls, ["ROUND_1_SCREENING"])
            self.assertEqual(report[0]["status"], "REJECTED")
            self.assertFalse(report[0]["screening_passed"])
            self.assertEqual(inputs["active_harness_file"].read_text(encoding="utf-8"), "active")

    def test_incomplete_or_failed_screening_is_interrupted(self):
        for mode in ("incomplete", "api_error", "missing_prediction"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                inputs = experiment_inputs(root)
                calls = []

                def mock_evaluate(dataset, run_name, harness_path, output_path):
                    calls.append(run_name)
                    if mode == "incomplete":
                        rows = result_rows(6, 6)
                    else:
                        rows = result_rows(7, 7)
                        if mode == "api_error":
                            rows[0]["error"] = "mock rate limit"
                            rows[0]["predicted"] = None
                        else:
                            rows[0]["predicted"] = None
                    write_jsonl(output_path, rows)

                report = run_experiment(rounds=1, evaluate_fn=mock_evaluate, **inputs)
                self.assertEqual(report[0]["status"], "INTERRUPTED")
                self.assertEqual(report[0]["interruption_stage"], "screening")
                self.assertEqual(calls, ["ROUND_1_SCREENING"])
                self.assertEqual(inputs["active_harness_file"].read_text(encoding="utf-8"), "active")

    def test_new_run_preserves_existing_round_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            inputs = experiment_inputs(root)
            log_dir = inputs["log_dir"]
            log_dir.mkdir()
            old_screen = log_dir / "round1_screening.jsonl"
            old_report = log_dir / "round1_results.json"
            old_screen.write_text("previous screening record\n", encoding="utf-8")
            old_report.write_text("previous report\n", encoding="utf-8")

            def mock_evaluate(dataset, run_name, harness_path, output_path):
                write_jsonl(output_path, result_rows(7, 6))

            run_experiment(rounds=1, evaluate_fn=mock_evaluate, **inputs)
            self.assertEqual(old_screen.read_text(encoding="utf-8"), "previous screening record\n")
            self.assertEqual(old_report.read_text(encoding="utf-8"), "previous report\n")
            self.assertEqual(len(list(log_dir.glob("round1_*_screening.jsonl"))), 1)
            self.assertEqual(len(list(log_dir.glob("experiment_report_*.json"))), 1)

    def test_failure_detection_uses_saved_baselines(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            row = {
                "question_id": 1, "question": "q", "expected": 2,
                "predicted": 1, "predicted_text": "response", "correct": False,
                "error": None,
            }
            write_jsonl(root / "search_baseline.jsonl", [row])
            write_jsonl(root / "heldout_baseline.jsonl", [dict(row, correct=True)])
            with patch.object(failure_logger, "LOG_DIR", root):
                failures = failure_logger.analyze_failures()
            saved = [json.loads(line) for line in (root / "failures.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(failures), 1)
            self.assertEqual(saved[0]["response"], "response")

    def test_diagnosis_and_revision_work_with_mocked_model_outputs(self):
        diagnosis_payload = json.dumps({
            "category": "reasoning_error", "explanation": "mock diagnosis",
            "evidence": "mock evidence", "suggested_instruction": "Check units.",
        })
        fake_response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=diagnosis_payload))])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: fake_response)))
        with patch.object(diagnosis_agent, "get_client_and_model", return_value=(fake_client, "mock")):
            diagnosis = diagnosis_agent.diagnose({
                "question": "q", "expected": 2, "predicted": 1,
                "response": "model text", "question_id": 1,
            })
        self.assertEqual(diagnosis["category"], "reasoning_error")

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            harness_dir = root / "harness"
            log_dir = root / "logs"
            harness_dir.mkdir()
            log_dir.mkdir()
            active = harness_dir / "harness.txt"
            active.write_text("Base instructions.", encoding="utf-8")
            (log_dir / "diagnosis.jsonl").write_text(json.dumps(diagnosis) + "\n", encoding="utf-8")
            revision_response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Check units before combining quantities."))])
            revision_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: revision_response)))
            with (
                patch.object(reviser, "HARNESS_DIR", harness_dir),
                patch.object(reviser, "LOG_DIR", log_dir),
                patch.object(reviser, "Groq", return_value=revision_client),
                patch.dict(os.environ, {"GROQ_API_KEY": "mock", "GROQ_MODEL": "mock"}),
            ):
                candidate_path = reviser.generate_candidate()
            self.assertIn("Check units", candidate_path.read_text(encoding="utf-8"))
            self.assertEqual(active.read_text(encoding="utf-8"), "Base instructions.")

    def test_q16_baseline_and_candidate_paths_are_evaluated_separately(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            harness_dir = root / "harness"
            experiments_dir = root / "experiments"
            harness_dir.mkdir()
            experiments_dir.mkdir()
            original_text = (runner_q16.HARNESS_DIR / "harness.txt").read_text(encoding="utf-8")
            candidate_text = (runner_q16.HARNESS_DIR / "harness_candidate.txt").read_text(encoding="utf-8")
            (harness_dir / "harness.txt").write_text(original_text, encoding="utf-8")
            (harness_dir / "harness_candidate.txt").write_text(candidate_text, encoding="utf-8")
            source_data = runner_q16.EXPERIMENTS_DIR / "q16_test.jsonl"
            (experiments_dir / "q16_test.jsonl").write_bytes(source_data.read_bytes())
            observed_harnesses = []

            def mock_prediction(question, harness):
                observed_harnesses.append(harness)
                return "\\boxed{\\$260}" if harness == original_text else "#### 100"

            with (
                patch.object(runner_q16, "HARNESS_DIR", harness_dir),
                patch.object(runner_q16, "EXPERIMENTS_DIR", experiments_dir),
                patch.object(runner_q16, "get_prediction", side_effect=mock_prediction),
            ):
                baseline = runner_q16.evaluate_q16(harness_dir / "harness.txt")
                candidate = runner_q16.evaluate_q16(harness_dir / "harness_candidate.txt")
            self.assertTrue(baseline["correct"])
            self.assertFalse(candidate["correct"])
            self.assertEqual(observed_harnesses, [original_text, candidate_text])
            self.assertTrue((experiments_dir / "q16_candidate_result.json").exists())


if __name__ == "__main__":
    unittest.main()