import json
import os
import shutil
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src import diagnosis_agent, evaluate_candidate, experiment_config, experiment_loop_mmlu_pro, failure_logger, reviser, runner, runner_q16, model_config, mmlu_pro_experiment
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
    baseline_heldout = write_jsonl(root / "baseline_heldout.jsonl", result_rows(30, 22))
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
    def test_math_final_test_pair_uses_same_dataset_after_decisions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            final_dataset = write_jsonl(root / "final_test.jsonl", [
                {"question": "final one", "answer": "A"},
                {"question": "final two", "answer": "B"},
            ])
            baseline_harness = root / "baseline.txt"
            selected_harness = root / "selected.txt"
            baseline_harness.write_text("original", encoding="utf-8")
            selected_harness.write_text("selected", encoding="utf-8")
            observations = []

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                observations.append((Path(dataset), Path(harness).read_text(encoding="utf-8")))
                write_jsonl(output, result_rows(2, 2))

            with (
                patch.object(experiment_loop_mmlu_pro, "FINAL_TEST_FILE", final_dataset),
                patch.object(experiment_loop_mmlu_pro, "RESULTS_DIR", root / "results"),
                patch.object(experiment_loop_mmlu_pro, "evaluate", side_effect=mock_evaluate),
            ):
                report_path = experiment_loop_mmlu_pro.evaluate_final_test_pair(
                    baseline_harness, selected_harness, "run-1", 0
                )
            report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(observations, [(final_dataset, "original"), (final_dataset, "selected")])
        self.assertFalse(report["used_for_acceptance"])
        self.assertTrue(report["baseline"]["complete_coverage"])
        self.assertTrue(report["selected"]["complete_coverage"])

    def test_math_final_test_is_called_only_after_candidate_decisions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            results_dir = root / "results"
            harness_dir = root / "harness"
            for path in (data_dir, results_dir, harness_dir):
                path.mkdir()
            (harness_dir / "harness.txt").write_text("original", encoding="utf-8")
            (harness_dir / "harness_candidate.txt").write_text("candidate", encoding="utf-8")
            final_dataset = write_jsonl(data_dir / "final_test.jsonl", [{"question": "final", "answer": "A"}])
            for name in ("search.jsonl", "heldout.jsonl", "screening.jsonl"):
                write_jsonl(data_dir / name, [{"question": name, "answer": "A"}])
            write_jsonl(results_dir / "search_baseline.jsonl", result_rows(1, 1))
            write_jsonl(results_dir / "heldout_baseline.jsonl", result_rows(1, 1))
            sequence = []

            def mock_loop(**kwargs):
                sequence.append("decisions_complete")
                (harness_dir / "harness.txt").write_text("selected", encoding="utf-8")
                return [{"accepted": True}]

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                sequence.append((Path(dataset), Path(harness).read_text(encoding="utf-8")))
                write_jsonl(output, result_rows(1, 1))

            with (
                patch.object(experiment_loop_mmlu_pro, "DATASET_DIR", data_dir),
                patch.object(experiment_loop_mmlu_pro, "RESULTS_DIR", results_dir),
                patch.object(experiment_loop_mmlu_pro, "SEARCH_FILE", data_dir / "search.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "HELDOUT_FILE", data_dir / "heldout.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "SCREENING_FILE", data_dir / "screening.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "FINAL_TEST_FILE", final_dataset),
                patch.object(experiment_loop_mmlu_pro, "BASELINE_SEARCH", results_dir / "search_baseline.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "BASELINE_HELDOUT", results_dir / "heldout_baseline.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "HARNESS_DIR", harness_dir),
                patch.object(experiment_loop_mmlu_pro, "run_experiment", side_effect=mock_loop),
                patch.object(experiment_loop_mmlu_pro, "evaluate", side_effect=mock_evaluate),
            ):
                result = experiment_loop_mmlu_pro.run_mmlu_pro_experiment(rounds=1, delay_seconds=0)
        self.assertEqual(result, [{"accepted": True}])
        self.assertEqual(sequence[0], "decisions_complete")
        self.assertEqual(sequence[1][0], final_dataset)
        self.assertEqual(sequence[2][0], final_dataset)
        self.assertEqual([sequence[1][1], sequence[2][1]], ["original", "selected"])

    def test_interrupted_math_decisions_never_trigger_final_test(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            results_dir = root / "results"
            harness_dir = root / "harness"
            for path in (data_dir, results_dir, harness_dir):
                path.mkdir()
            (harness_dir / "harness.txt").write_text("original", encoding="utf-8")
            (harness_dir / "harness_candidate.txt").write_text("candidate", encoding="utf-8")
            for name in ("search.jsonl", "heldout.jsonl", "screening.jsonl", "final_test.jsonl"):
                write_jsonl(data_dir / name, [{"question": name, "answer": "A"}])
            for name in ("search_baseline.jsonl", "heldout_baseline.jsonl"):
                write_jsonl(results_dir / name, result_rows(1, 1))
            with (
                patch.object(experiment_loop_mmlu_pro, "DATASET_DIR", data_dir),
                patch.object(experiment_loop_mmlu_pro, "RESULTS_DIR", results_dir),
                patch.object(experiment_loop_mmlu_pro, "SEARCH_FILE", data_dir / "search.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "HELDOUT_FILE", data_dir / "heldout.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "SCREENING_FILE", data_dir / "screening.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "FINAL_TEST_FILE", data_dir / "final_test.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "BASELINE_SEARCH", results_dir / "search_baseline.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "BASELINE_HELDOUT", results_dir / "heldout_baseline.jsonl"),
                patch.object(experiment_loop_mmlu_pro, "HARNESS_DIR", harness_dir),
                patch.object(experiment_loop_mmlu_pro, "run_experiment", return_value=[{"status": "INTERRUPTED"}]),
                patch.object(experiment_loop_mmlu_pro, "evaluate") as evaluate,
            ):
                result = experiment_loop_mmlu_pro.run_mmlu_pro_experiment(rounds=1, delay_seconds=0)
        self.assertEqual(result, [{"status": "INTERRUPTED"}])
        evaluate.assert_not_called()

    def test_acceptance_threshold_is_configurable_and_defaults_to_six(self):
        self.assertEqual(experiment_config.get_acceptance_threshold({}), 6)
        self.assertEqual(
            experiment_config.get_acceptance_threshold({"RSI_ACCEPTANCE_THRESHOLD": "8"}),
            8,
        )
        for value in ("invalid", "-1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                experiment_config.get_acceptance_threshold({"RSI_ACCEPTANCE_THRESHOLD": value})

    def test_cloudflare_config_uses_defaults_and_requires_credentials(self):
        config = model_config.get_model_config({
            "CLOUDFLARE_ACCOUNT_ID": " account ",
            "CLOUDFLARE_API_TOKEN": " token ",
            "CLOUDFLARE_MODEL": " ",
        })
        self.assertEqual(config["account_id"], "account")
        self.assertEqual(config["api_token"], "token")
        self.assertEqual(config["model"], "@cf/meta/llama-3.1-8b-instruct-fp8-fast")
        with self.assertRaisesRegex(RuntimeError, "CLOUDFLARE_ACCOUNT_ID"):
            model_config.get_model_config({"CLOUDFLARE_API_TOKEN": "token"})

    def test_cloudflare_request_uses_timeout_and_retries_rate_limit(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"choices": []}'
        rate_limit = urllib.error.HTTPError(
            "https://example.test", 429, "rate limited", {}, None
        )
        rate_limit.read = Mock(return_value=b'{"error":"busy"}')
        with (
            patch.object(model_config.urllib.request, "urlopen", side_effect=[rate_limit, response]) as urlopen,
            patch.object(model_config.time, "sleep") as sleep,
        ):
            client = model_config.get_client(
                max_retries=1,
                timeout=4.5,
                environ={"CLOUDFLARE_ACCOUNT_ID": "account", "CLOUDFLARE_API_TOKEN": "token"},
            )
            client.create_completion({"model": "model"})
        self.assertEqual(urlopen.call_args_list[0].kwargs["timeout"], 4.5)
        self.assertEqual(urlopen.call_args_list[1].kwargs["timeout"], 4.5)
        sleep.assert_called_once_with(0.25)

    def test_cloudflare_retries_transient_network_and_server_errors(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"choices": []}'
        server_error = urllib.error.HTTPError(
            "https://example.test", 503, "unavailable", {}, None
        )
        server_error.read = Mock(return_value=b"maintenance")
        with (
            patch.object(model_config.urllib.request, "urlopen", side_effect=[TimeoutError("temporary"), server_error, response]) as urlopen,
            patch.object(model_config.time, "sleep"),
        ):
            client = model_config.get_client(
                max_retries=2,
                environ={"CLOUDFLARE_ACCOUNT_ID": "account", "CLOUDFLARE_API_TOKEN": "token"},
            )
            client.create_completion({"model": "model"})
        self.assertEqual(urlopen.call_count, 3)

    def test_cloudflare_does_not_retry_non_retryable_http_errors(self):
        unauthorized = urllib.error.HTTPError(
            "https://example.test", 401, "unauthorized", {}, None
        )
        unauthorized.read = Mock(return_value=b"invalid credentials")
        with (
            patch.object(model_config.urllib.request, "urlopen", side_effect=unauthorized) as urlopen,
            patch.object(model_config.time, "sleep") as sleep,
        ):
            client = model_config.get_client(
                max_retries=3,
                environ={"CLOUDFLARE_ACCOUNT_ID": "account", "CLOUDFLARE_API_TOKEN": "token"},
            )
            with self.assertRaisesRegex(model_config.CloudflareAPIError, "HTTP 401.*invalid credentials") as raised:
                client.create_completion({"model": "model"})
        self.assertEqual(raised.exception.status_code, 401)
        urlopen.assert_called_once()
        sleep.assert_not_called()

    def test_clean_dataset_integrity_exclusions_and_no_overlap(self):
        project = Path(__file__).resolve().parents[1]
        originals = [project / "data/search.jsonl", project / "data/heldout.jsonl"]
        original_bytes = {path: path.read_bytes() for path in originals}
        manifest_path = project / "data/clean_exclusions.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir) / "data"
            data_dir.mkdir()
            for name in ("search.jsonl", "heldout.jsonl", "clean_exclusions.json"):
                shutil.copyfile(project / "data" / name, data_dir / name)
            counts = build_clean_datasets(data_dir=data_dir)
            clean_search = read_jsonl(data_dir / "search_clean.jsonl")
            clean_heldout = read_jsonl(data_dir / "heldout_clean.jsonl")
            screening = read_jsonl(data_dir / "search_clean_screening.jsonl")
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
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            data_dir.mkdir()
            for name in ("search.jsonl", "heldout.jsonl", "clean_exclusions.json"):
                shutil.copyfile(project / "data" / name, data_dir / name)
            build_clean_datasets(data_dir=data_dir)
            output = root / "replay.jsonl"
            rows = replay_clean_baseline(
                data_dir / "search_clean.jsonl",
                project / "logs/search_baseline.jsonl",
                output,
            )
            self.assertEqual(len(rows), 28)
            self.assertEqual(sum(bool(row["correct"]) for row in rows), 28)
            self.assertTrue(all(row["predicted_text"] is None for row in rows))

    def test_clean_loop_offline_replay_stops_at_nonimproving_search(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            log_dir = root / "logs"
            harness_dir = root / "harness"
            data_dir.mkdir()
            log_dir.mkdir()
            harness_dir.mkdir()
            for name in ("search.jsonl", "heldout.jsonl", "clean_exclusions.json"):
                shutil.copyfile(project / "data" / name, data_dir / name)
            for name in ("search_baseline.jsonl", "heldout_baseline.jsonl"):
                shutil.copyfile(project / "logs" / name, log_dir / name)
            for name in ("harness.txt", "harness_candidate.txt"):
                shutil.copyfile(project / "harness" / name, harness_dir / name)
            summary = run_clean_replay(data_dir, log_dir, harness_dir)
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
        truncated_response = r"The yearly rate is 10%. Future value = 100\;\\frac{(1+r)^{n}-1}{r}=100\\"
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
        with (
            patch.object(model_config, "get_model_config", return_value={"provider": "cloudflare", "model": "@cf/meta/llama-3.1-8b-instruct-fp8-fast"}),
            patch.object(model_config, "get_client", return_value=client),
        ):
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
                runner.evaluate(
                    dataset,
                    "Q3_TRUNCATED",
                    harness,
                    output,
                    delay_seconds=0,
                    invalid_output=root / "q3_invalid.jsonl",
                    api_error_output=root / "q3_api_errors.jsonl",
                )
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
                accuracy = runner.evaluate(
                    dataset,
                    "MOCK",
                    harness,
                    output,
                    delay_seconds=0,
                    invalid_output=root / "mock_invalid.jsonl",
                    api_error_output=root / "mock_api_errors.jsonl",
                )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(accuracy, 50)
            self.assertTrue(rows[0]["correct"])
            self.assertEqual(rows[1]["error"], "offline mock")
            self.assertIsNone(rows[1]["predicted"])

    def test_resume_skips_completed_questions_and_keeps_one_row_per_question(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = write_jsonl(root / "input.jsonl", [
                {"question": "first", "answer": "#### 2"},
                {"question": "second", "answer": "#### 3"},
            ])
            harness = root / "harness.txt"
            harness.write_text("mock harness", encoding="utf-8")
            output = root / "results.jsonl"
            write_jsonl(output, [
                {"question_id": 1, "predicted": 2, "expected": 2, "correct": True, "error": None},
                {"question_id": 1, "predicted": 2, "expected": 2, "correct": True, "error": None},
            ])
            calls = []
            with patch.object(runner, "get_prediction", side_effect=lambda *args: calls.append(args) or "#### 3"):
                score = runner.evaluate(
                    dataset,
                    "RESUME",
                    harness,
                    output,
                    delay_seconds=0,
                    invalid_output=root / "invalid.jsonl",
                    api_error_output=root / "api_errors.jsonl",
                )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["question_id"] for row in rows], [1, 2])
        self.assertEqual(score, 100)

    def test_accuracy_uses_full_question_denominator_for_invalid_and_api_errors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = write_jsonl(root / "input.jsonl", [
                {"question": "first", "answer": "#### 2"},
                {"question": "second", "answer": "#### 3"},
                {"question": "third", "answer": "#### 4"},
            ])
            harness = root / "harness.txt"
            harness.write_text("mock harness", encoding="utf-8")
            invalid = root / "invalid.jsonl"
            api_errors = root / "api_errors.jsonl"
            with patch.object(runner, "get_prediction", side_effect=["#### 2", "I am unsure", RuntimeError("offline")]):
                score = runner.evaluate(
                    dataset,
                    "DENOMINATOR",
                    harness,
                    root / "results.jsonl",
                    delay_seconds=0,
                    invalid_output=invalid,
                    api_error_output=api_errors,
                )
            self.assertAlmostEqual(score, 100 / 3)
            self.assertEqual(len(invalid.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(len(api_errors.read_text(encoding="utf-8").splitlines()), 1)

    def test_acceptance_requires_search_gain_and_heldout_nonregression(self):
        self.assertTrue(evaluate_candidate.accepts_candidate(6, 0))
        self.assertFalse(evaluate_candidate.accepts_candidate(6, 1))
        self.assertFalse(evaluate_candidate.accepts_candidate(5, 0))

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
            {"screen_correct": 7, "search_correct": 29, "heldout_correct": 28,
             "status": "ACCEPTED", "calls": ["SCREENING", "SEARCH", "HELDOUT"], "promoted": True},
            {"screen_correct": 7, "search_correct": 28, "heldout_correct": 29,
             "status": "REJECTED", "calls": ["SCREENING", "SEARCH"], "promoted": False},
            {"screen_correct": 7, "search_correct": 29, "heldout_correct": 27,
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
        with (
            patch.object(model_config, "get_client", return_value=fake_client),
            patch.object(model_config, "get_model_config", return_value={"provider": "cloudflare", "model": "@cf/meta/llama-3.1-8b-instruct-fp8-fast"}),
        ):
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
                patch.object(model_config, "get_client", return_value=revision_client),
                patch.object(model_config, "get_model_config", return_value={"provider": "cloudflare", "model": "@cf/meta/llama-3.1-8b-instruct-fp8-fast"}),
            ):
                candidate_path = reviser.generate_candidate()
            self.assertIn("Check units", candidate_path.read_text(encoding="utf-8"))
            self.assertEqual(active.read_text(encoding="utf-8"), "Base instructions.")

    def test_active_model_callers_use_the_shared_cloudflare_model(self):
        environ = {
            "CLOUDFLARE_ACCOUNT_ID": "account",
            "CLOUDFLARE_API_TOKEN": "token",
            "CLOUDFLARE_MODEL": "@cf/meta/llama-3.1-8b-instruct-fp8-fast",
        }
        config = model_config.get_model_config(environ)
        self.assertEqual(config["provider"], "cloudflare")
        self.assertEqual(config["model"], "@cf/meta/llama-3.1-8b-instruct-fp8-fast")

        fake_response = SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(content="#### 2"),
        )])
        observed = []

        class FakeCompletions:
            def create(self, **kwargs):
                observed.append(kwargs["model"])
                return fake_response

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        with (
            patch.object(model_config, "get_model_config", return_value=config),
            patch.object(model_config, "get_client", return_value=fake_client),
        ):
            runner.get_prediction("question", "harness")
            mmlu_pro_experiment.get_model()
        self.assertEqual(set(observed), {"@cf/meta/llama-3.1-8b-instruct-fp8-fast"})

    def test_no_sim_variant_neither_reads_nor_writes_shared_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            starting = root / "harness.txt"
            starting.write_text("base harness", encoding="utf-8")
            run_dir = root / "no_sim"
            (root / "harness").mkdir()

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                write_jsonl(output, result_rows(10, 8))
                return 80

            with (
                patch.object(mmlu_pro_experiment, "HARNESS_DIR", root / "harness"),
                patch.object(mmlu_pro_experiment, "evaluate", side_effect=mock_evaluate),
                patch.object(mmlu_pro_experiment, "generate_edit", return_value=("edit", "base harness\n\nedit", "@cf/meta/llama-3.1-8b-instruct-fp8-fast")),
                patch.object(mmlu_pro_experiment, "load_sim_memory") as load_memory,
                patch.object(mmlu_pro_experiment, "append_sim_memory") as append_memory,
                patch.object(mmlu_pro_experiment, "validation_counts", return_value=(6, 0, 6)),
            ):
                mmlu_pro_experiment.run_variant("math", starting, "no_sim", 1, run_dir, 0)

            load_memory.assert_not_called()
            append_memory.assert_not_called()

    def test_sim_memory_is_scoped_to_experiment_category_and_sim_variant(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with patch.object(mmlu_pro_experiment, "LOG_DIR", root):
                mmlu_pro_experiment.append_sim_memory({
                    "experiment_id": "experiment-a",
                    "run_id": "run-1",
                    "round": 1,
                    "dataset": "math",
                    "variant": "sim",
                    "accepted": True,
                    "edit": "Relevant prior edit",
                }, "experiment-a")
                mmlu_pro_experiment.append_sim_memory({
                    "experiment_id": "experiment-a",
                    "run_id": "run-1",
                    "round": 1,
                    "dataset": "math",
                    "variant": "sim",
                    "accepted": True,
                    "problem": ["triangle perimeter geometry"],
                    "edit": "Relevant prior edit",
                }, "experiment-a")
                mmlu_pro_experiment.append_sim_memory({
                    "experiment_id": "experiment-a",
                    "run_id": "run-2",
                    "dataset": "physics",
                    "variant": "sim",
                    "accepted": False,
                    "edit": "Other category edit",
                }, "experiment-a")
                mmlu_pro_experiment.append_sim_memory({
                    "experiment_id": "experiment-a",
                    "run_id": "run-3",
                    "dataset": "math",
                    "variant": "no_sim",
                    "accepted": True,
                    "edit": "No-SIM must be excluded",
                }, "experiment-a")
                self.assertEqual(
                    [row["edit"] for row in mmlu_pro_experiment.load_sim_memory("math", "sim", "experiment-a")],
                    ["Relevant prior edit"],
                )
                self.assertEqual(
                    mmlu_pro_experiment.load_sim_memory("math", "sim", "experiment-b"),
                    [],
                )
                self.assertEqual(
                    len(mmlu_pro_experiment.read_jsonl(mmlu_pro_experiment.sim_memory_path("experiment-a"))),
                    3,
                )

    def test_search_only_failures_exclude_api_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = write_jsonl(Path(temp_dir) / "search.jsonl", [
                {"question_id": 1, "correct": False, "error": None, "predicted": 1, "expected": 2},
                {"question_id": 2, "correct": False, "error": "timeout", "predicted": None},
                {"question_id": 3, "correct": False, "error": None, "predicted": None},
                {"question_id": 4, "correct": True, "error": None, "predicted": 4},
            ])
            failures = mmlu_pro_experiment.load_search_failures(path)
        self.assertEqual([row["question_id"] for row in failures], [1])

    def test_validation_coverage_mismatch_is_inconclusive(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            baseline = write_jsonl(root / "baseline.jsonl", [
                {"question_id": 1, "correct": False, "error": None, "predicted": 0, "expected": 1},
                {"question_id": 2, "correct": True, "error": None, "predicted": 1, "expected": 1},
                {"question_id": 3, "correct": False, "error": "timeout", "predicted": None, "expected": 1},
                {"question_id": 4, "correct": True, "error": None, "predicted": None, "expected": 1},
            ])
            candidate = write_jsonl(root / "candidate.jsonl", [
                {"question_id": 1, "correct": True, "error": None, "predicted": 1, "expected": 1},
                {"question_id": 2, "correct": False, "error": None, "predicted": 0, "expected": 1},
                {"question_id": 3, "correct": True, "error": None, "predicted": 1, "expected": 1},
                {"question_id": 4, "correct": True, "error": None, "predicted": None, "expected": 1},
            ])
            with self.assertRaises(mmlu_pro_experiment.IncompleteValidationError) as raised:
                mmlu_pro_experiment.validation_counts(
                    "math", baseline, candidate, expected_ids={1, 2, 3, 4}
                )
        self.assertEqual(raised.exception.coverage["baseline"]["api_errors"], 1)
        self.assertEqual(raised.exception.coverage["baseline"]["invalid_predictions"], 1)
        self.assertEqual(raised.exception.coverage["candidate"]["api_errors"], 0)
        self.assertEqual(raised.exception.coverage["candidate"]["invalid_predictions"], 1)

    def test_validation_counts_compare_every_expected_question(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            baseline = write_jsonl(root / "baseline.jsonl", result_rows(8, 2))
            candidate = write_jsonl(root / "candidate.jsonl", result_rows(8, 8))
            fixed, broke, diff = mmlu_pro_experiment.validation_counts(
                "math", baseline, candidate, expected_ids=set(range(1, 9))
            )
        self.assertEqual((fixed, broke, diff), (6, 0, 6))

    def test_metrics_exclude_api_errors_and_invalid_responses(self):
        metrics = mmlu_pro_experiment.accuracy([
            {"correct": True, "error": None, "predicted": 1, "expected": 1},
            {"correct": False, "error": None, "predicted": 0, "expected": 1},
            {"correct": False, "error": None, "predicted": None, "expected": 1},
            {"correct": False, "error": "timeout", "predicted": None, "expected": 1},
        ])
        self.assertEqual(metrics["valid_evaluations"], 2)
        self.assertEqual(metrics["invalid_evaluations"], 1)
        self.assertEqual(metrics["api_error_evaluations"], 1)
        self.assertEqual(metrics["accuracy"], 25.0)

    def test_variant_does_not_evaluate_final_test_before_all_decisions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            starting = root / "harness.txt"
            starting.write_text("base", encoding="utf-8")
            run_dir = root / "math_sim"
            (root / "harness").mkdir()
            calls = []

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                calls.append(run_name)
                write_jsonl(output, result_rows(10, 8))
                return 80

            with (
                patch.object(mmlu_pro_experiment, "HARNESS_DIR", root / "harness"),
                patch.object(mmlu_pro_experiment, "evaluate", side_effect=mock_evaluate),
                patch.object(mmlu_pro_experiment, "generate_edit", return_value=("edit", "base\n\nedit", "@cf/meta/llama-3.1-8b-instruct-fp8-fast")),
                patch.object(mmlu_pro_experiment, "validation_counts", return_value=(6, 0, 6)),
                patch.object(mmlu_pro_experiment, "append_sim_memory") as append_memory,
            ):
                mmlu_pro_experiment.run_variant("math", starting, "sim", 1, run_dir, 0)

            self.assertFalse(any("final_test" in name for name in calls))

    def test_final_test_pair_uses_identical_questions_and_reports_both_harnesses(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = write_jsonl(root / "final.jsonl", [
                {"question": f"q{index}", "answer": "A"} for index in range(4)
            ])
            baseline_harness = root / "baseline.txt"
            selected_harness = root / "selected.txt"
            baseline_harness.write_text("original", encoding="utf-8")
            selected_harness.write_text("selected", encoding="utf-8")
            observations = []

            def mock_evaluate(dataset_file, run_name, harness, output, **kwargs):
                observations.append((Path(dataset_file), Path(harness).read_text(encoding="utf-8"), kwargs))
                write_jsonl(output, result_rows(4, 3))

            with patch.object(mmlu_pro_experiment, "evaluate", side_effect=mock_evaluate):
                reports = mmlu_pro_experiment.evaluate_final_test_pair(
                    "math", baseline_harness, selected_harness, dataset,
                    root / "results", 0, "experiment", "run",
                )
        self.assertEqual([row[0] for row in observations], [dataset, dataset])
        self.assertEqual([row[1] for row in observations], ["original", "selected"])
        self.assertEqual(reports["baseline"]["total"], 4)
        self.assertEqual(reports["selected"]["accuracy"], 75)

    def test_demo_and_full_orchestration_defer_paired_final_tests(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            demo_root = root / "demo_data"
            variant_calls = []
            final_calls = []

            def mock_demo_variant(category, starting, run_dir, delay, variant, demo_root, experiment_id, run_id):
                variant_calls.append((category, variant, starting.read_text(encoding="utf-8")))
                selected = Path(run_dir) / "harness.txt"
                selected.parent.mkdir(parents=True, exist_ok=True)
                selected.write_text(starting.read_text(encoding="utf-8"), encoding="utf-8")
                return {"selected_harness": str(selected), "run_id": run_id}

            with (
                patch.object(mmlu_pro_experiment, "LOG_DIR", root / "logs"),
                patch.object(mmlu_pro_experiment, "create_demo_splits", return_value=demo_root),
                patch.object(mmlu_pro_experiment, "run_variant_demo", side_effect=mock_demo_variant),
                patch.object(mmlu_pro_experiment, "evaluate_final_test_pair", side_effect=lambda *args: final_calls.append(args[0]) or {}),
            ):
                mmlu_pro_experiment.run_demo(delay=0)
            self.assertEqual(len(variant_calls), 4)
            self.assertEqual(len(final_calls), 4)
            self.assertTrue(all(prompt == variant_calls[0][2] for _, _, prompt in variant_calls))

    def test_full_run_resumes_checkpoint_without_replacing_prior_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            log_dir = root / "logs"
            harness_dir = root / "harness"
            harness_dir.mkdir()
            source_harness = harness_dir / "harness.txt"
            source_harness.write_text("frozen prompt", encoding="utf-8")
            split_paths = {}
            for category in ("math", "physics"):
                category_dir = root / "data" / category
                split_paths[category] = {}
                for split in ("search", "validation", "final_test"):
                    split_paths[category][split] = write_jsonl(
                        category_dir / f"{split}.jsonl",
                        [{"question": f"{category}-{split}-{index}", "answer": "A"} for index in (1, 2)],
                    )

            variant_calls = []
            final_calls = []
            failed_once = {"value": False}

            def mock_baseline(category, harness, run_dir, **kwargs):
                for split in ("search", "validation"):
                    write_jsonl(run_dir / f"{category}_baseline_{split}.jsonl", result_rows(2, 2))
                return {"search": {"accuracy": 100}, "validation": {"accuracy": 100}}

            def mock_variant(category, starting, variant, rounds, run_dir, delay, **kwargs):
                variant_calls.append({
                    "category": category,
                    "variant": variant,
                    "experiment_id": kwargs["experiment_id"],
                    "run_id": kwargs.get("run_id"),
                    "resume": kwargs["resume"],
                })
                active = run_dir / "harness.txt"
                active.parent.mkdir(parents=True, exist_ok=True)
                if not active.exists():
                    active.write_text(starting.read_text(encoding="utf-8"), encoding="utf-8")
                if not failed_once["value"]:
                    failed_once["value"] = True
                    return {
                        "category": category, "variant": variant,
                        "experiment_id": kwargs["experiment_id"], "run_id": "stable-sim-run",
                        "baseline": {}, "rounds": [], "selected_harness": str(active),
                        "interrupted": True,
                    }
                return {
                    "category": category, "variant": variant,
                    "experiment_id": kwargs["experiment_id"], "run_id": kwargs.get("run_id") or f"{category}-{variant}",
                    "baseline": {}, "rounds": [], "selected_harness": str(active),
                    "interrupted": False,
                }

            def mock_final(category, baseline, selected, dataset, run_dir, delay, experiment_id, run_id):
                final_calls.append((category, Path(dataset), experiment_id, run_id))
                is_complete = len(final_calls) > 1
                return {
                    "baseline": {"total": 2, "complete_coverage": is_complete},
                    "selected": {"total": 2, "complete_coverage": True},
                }

            with (
                patch.object(mmlu_pro_experiment, "LOG_DIR", log_dir),
                patch.object(mmlu_pro_experiment, "HARNESS_DIR", harness_dir),
                patch.object(mmlu_pro_experiment, "experiment_dataset_paths", side_effect=lambda category, snapshot: split_paths[category]),
                patch.object(mmlu_pro_experiment, "validate_experiment_datasets", return_value={
                    "math": {"valid": True, "manifest_sha256": "math-manifest", "source_revision": None, "revision_pinned": False},
                    "physics": {"valid": True, "manifest_sha256": "physics-manifest", "source_revision": None, "revision_pinned": False},
                }),
                patch.object(mmlu_pro_experiment, "evaluate_splits", side_effect=mock_baseline),
                patch.object(mmlu_pro_experiment, "run_variant", side_effect=mock_variant),
                patch.object(mmlu_pro_experiment, "evaluate_final_test_pair", side_effect=mock_final),
            ):
                dataset_root = root / "snapshot"
                first_report = mmlu_pro_experiment.run_full(delay=0, dataset_root=dataset_root)
                experiment_id = first_report["experiment_id"]
                experiment_dir = log_dir / "mmlu_pro_full_runs" / experiment_id
                report_path = experiment_dir / "experiment_report.json"
                report_path.write_text("preserve prior report", encoding="utf-8")
                partial_report = mmlu_pro_experiment.run_full(
                    delay=0,
                    resume_experiment_id=experiment_id,
                    dataset_root=dataset_root,
                )
                resumed_report = mmlu_pro_experiment.run_full(
                    delay=0,
                    resume_experiment_id=experiment_id,
                    dataset_root=dataset_root,
                )

            self.assertEqual(variant_calls[0]["resume"], False)
            self.assertEqual(variant_calls[1]["resume"], True)
            self.assertEqual(variant_calls[1]["experiment_id"], experiment_id)
            self.assertEqual(variant_calls[1]["run_id"], "stable-sim-run")
            self.assertEqual(
                resumed_report["configuration"]["dataset_root"],
                str(dataset_root.resolve()),
            )
            self.assertFalse(partial_report["math"]["sim"]["final_test"]["baseline"]["complete_coverage"])
            self.assertEqual(len(final_calls), 5)
            self.assertEqual(report_path.read_text(encoding="utf-8"), "preserve prior report")
            self.assertNotEqual(resumed_report["report_path"], str(report_path))
            self.assertTrue(Path(resumed_report["report_path"]).is_file())

    def test_sim_and_no_sim_start_from_identical_harness_and_conditions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            starting = root / "harness.txt"
            starting.write_text("identical base harness", encoding="utf-8")
            observations = {}
            (root / "harness").mkdir()

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                observations.setdefault(run_name.split("_")[0], []).append(harness.read_text(encoding="utf-8"))
                write_jsonl(output, result_rows(10, 8))
                return 80

            with (
                patch.object(mmlu_pro_experiment, "HARNESS_DIR", root / "harness"),
                patch.object(mmlu_pro_experiment, "evaluate", side_effect=mock_evaluate),
                patch.object(mmlu_pro_experiment, "generate_edit", return_value=("edit", "identical base harness\n\nedit", "@cf/meta/llama-3.1-8b-instruct-fp8-fast")),
                patch.object(mmlu_pro_experiment, "validation_counts", return_value=(6, 0, 6)),
                patch.object(mmlu_pro_experiment, "append_sim_memory") as append_memory,
            ):
                mmlu_pro_experiment.run_variant("math", starting, "sim", 1, root / "sim", 0)
                mmlu_pro_experiment.run_variant("math", starting, "no_sim", 1, root / "no_sim", 0)

            self.assertTrue(starting.read_text(encoding="utf-8") == "identical base harness")

    def test_validation_coverage_rejects_duplicate_and_incomplete_rows(self):
        expected_ids = {1, 2}
        records = [
            {"question_id": 1, "predicted": "A", "expected": "A", "correct": True, "error": None},
            {"question_id": 1, "predicted": "B", "expected": "A", "correct": False, "error": None},
            {"question_id": 2, "predicted": None, "expected": "B", "correct": False, "error": None, "error_type": "invalid_response"},
        ]
        coverage = mmlu_pro_experiment.summarize_validation_coverage(records, expected_ids)
        self.assertEqual(coverage["duplicate_question_ids"], 1)
        self.assertEqual(coverage["invalid_predictions"], 1)
        self.assertEqual(coverage["missing_predictions"], 0)

    def test_sim_memory_is_experiment_and_variant_scoped_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            record = {
                "problem": ["sample question"],
                "edit": "recheck options",
                "reason": "test record",
                "predicted_fixes": ["sample fix"],
                "fixed": 0,
                "broke": 1,
                "accepted": False,
                "dataset": "math",
                "variant": "sim",
                "model": "mock-model",
                "round": 1,
                "experiment_id": "experiment-a",
                "run_id": "run-a",
            }
            with patch.object(mmlu_pro_experiment, "LOG_DIR", Path(temp_dir)):
                mmlu_pro_experiment.append_sim_memory(record, "experiment-a")
                mmlu_pro_experiment.append_sim_memory(record, "experiment-a")
                self.assertEqual(
                    len(mmlu_pro_experiment.load_sim_memory("math", "sim", "experiment-a")),
                    1,
                )
                self.assertEqual(
                    mmlu_pro_experiment.load_sim_memory("physics", "sim", "experiment-a"),
                    [],
                )
                self.assertEqual(
                    mmlu_pro_experiment.load_sim_memory("math", "no_sim", "experiment-a"),
                    [],
                )
                self.assertEqual(
                    mmlu_pro_experiment.load_sim_memory("math", "sim", "experiment-b"),
                    [],
                )

    def test_demo_stops_before_revision_when_candidate_search_is_incomplete(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            demo_root = root / "demo"
            category_root = demo_root / "mmlu_pro_math"
            category_root.mkdir(parents=True)
            for split in ("search", "validation", "final_test"):
                write_jsonl(category_root / f"{split}.jsonl", [
                    {"task_type": "multiple_choice", "question": f"{split} one", "options": ["a", "b", "c", "d"], "answer": "A"},
                    {"task_type": "multiple_choice", "question": f"{split} two", "options": ["a", "b", "c", "d"], "answer": "A"},
                ])
            starting = root / "harness.txt"
            starting.write_text("base harness", encoding="utf-8")
            calls = []

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                calls.append(run_name)
                rows = result_rows(1, 1) if "candidate_search" in run_name else result_rows(2, 2)
                write_jsonl(output, rows)
                return 100

            with (
                patch.object(mmlu_pro_experiment, "evaluate", side_effect=mock_evaluate),
                patch.object(mmlu_pro_experiment, "generate_edit") as generate_edit,
            ):
                report = mmlu_pro_experiment.run_variant_demo(
                    "math", starting, root / "run", 0, "sim",
                    demo_root=demo_root, experiment_id="exp", run_id="run",
                )

            self.assertTrue(report["interrupted"])
            self.assertEqual(report["validation_status"], "INCONCLUSIVE")
            self.assertIn("Candidate search", report["reason"])
            generate_edit.assert_not_called()
            self.assertEqual(len(calls), 3)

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