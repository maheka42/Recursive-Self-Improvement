"""MMLU-Pro Math baseline and candidate experiment entry point.

Run baseline and candidate evaluation explicitly; both commands make model API calls.
Dataset preparation/validation are separate offline commands.
"""
import argparse
import json
import shutil
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment_loop import run_experiment
from src.paths import DATA_DIR, HARNESS_DIR, LOG_DIR
from src.runner import evaluate

DATASET_DIR = DATA_DIR / "mmlu_pro_math"
RESULTS_DIR = LOG_DIR / "mmlu_pro_math"
SEARCH_FILE = DATASET_DIR / "search.jsonl"
HELDOUT_FILE = DATASET_DIR / "heldout.jsonl"
FINAL_TEST_FILE = DATASET_DIR / "final_test.jsonl"
SCREENING_FILE = DATASET_DIR / "screening.jsonl"
BASELINE_SEARCH = RESULTS_DIR / "search_baseline.jsonl"
BASELINE_HELDOUT = RESULTS_DIR / "heldout_baseline.jsonl"


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate_final_test_pair(baseline_harness, selected_harness, run_id, delay_seconds):
    if not FINAL_TEST_FILE.is_file():
        raise FileNotFoundError(
            f"Final-test dataset is missing: {FINAL_TEST_FILE}. "
            "Prepare a versioned MMLU-Pro Math snapshot before evaluating."
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    expected_ids = set(range(1, len(read_jsonl(FINAL_TEST_FILE)) + 1))
    reports = {}
    for label, harness in (("baseline", baseline_harness), ("selected", selected_harness)):
        output = RESULTS_DIR / f"final_test_{run_id}_{label}.jsonl"
        evaluate(
            FINAL_TEST_FILE,
            f"MMLU_PRO_FINAL_TEST_{label.upper()}_{run_id}",
            harness,
            output,
            delay_seconds=delay_seconds,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=RESULTS_DIR / f"final_test_{run_id}_{label}_invalid.jsonl",
            api_error_output=RESULTS_DIR / f"final_test_{run_id}_{label}_api_errors.jsonl",
        )
        rows = read_jsonl(output)
        valid = [
            row for row in rows
            if row.get("error") is None and row.get("predicted") is not None
        ]
        ids = [row.get("question_id") for row in rows]
        reports[label] = {
            "correct": sum(bool(row.get("correct")) for row in valid),
            "valid_predictions": len(valid),
            "invalid_predictions": sum(row.get("error") is None and row.get("predicted") is None for row in rows),
            "api_errors": sum(row.get("error") is not None for row in rows),
            "total": len(expected_ids),
            "complete_coverage": set(ids) == expected_ids and len(ids) == len(set(ids)) and len(valid) == len(expected_ids),
            "accuracy": 100 * sum(bool(row.get("correct")) for row in valid) / len(expected_ids) if expected_ids else 0.0,
            "results_file": str(output),
        }
    report_path = RESULTS_DIR / f"final_test_report_{run_id}.json"
    report_path.write_text(json.dumps({
        "run_id": run_id,
        "dataset": str(FINAL_TEST_FILE),
        "baseline": reports["baseline"],
        "selected": reports["selected"],
        "used_for_acceptance": False,
    }, indent=2), encoding="utf-8")
    return report_path


def evaluate_baselines(delay_seconds=1.0):
    """Evaluate the active harness on the fixed MMLU-Pro splits."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    search_accuracy = evaluate(
        SEARCH_FILE, "MMLU_PRO_SEARCH_BASELINE", HARNESS_DIR / "harness.txt",
        BASELINE_SEARCH, delay_seconds=delay_seconds,
    )
    heldout_accuracy = evaluate(
        HELDOUT_FILE, "MMLU_PRO_HELDOUT_BASELINE", HARNESS_DIR / "harness.txt",
        BASELINE_HELDOUT, delay_seconds=delay_seconds,
    )
    return {"search_accuracy": search_accuracy, "heldout_accuracy": heldout_accuracy}


def run_mmlu_pro_experiment(rounds=3, delay_seconds=1.0):
    """Run the existing staged acceptance policy on MMLU-Pro Math."""
    if not FINAL_TEST_FILE.is_file():
        raise FileNotFoundError(
            f"Final-test dataset is missing: {FINAL_TEST_FILE}. "
            "Prepare a versioned MMLU-Pro Math snapshot before running the experiment."
        )
    if not BASELINE_SEARCH.exists() or not BASELINE_HELDOUT.exists():
        raise FileNotFoundError(
            "Baseline files are missing. Run this module with --baseline first."
        )

    def evaluate_with_delay(dataset, run_name, harness, output):
        return evaluate(
            dataset, run_name, harness, output, delay_seconds=delay_seconds,
            stop_on_api_error=True, max_retries=0,
        )

    run_id = uuid.uuid4().hex
    baseline_snapshot = RESULTS_DIR / f"baseline_harness_{run_id}.txt"
    selected_snapshot = RESULTS_DIR / f"selected_harness_{run_id}.txt"
    shutil.copyfile(HARNESS_DIR / "harness.txt", baseline_snapshot)
    reports = run_experiment(
        rounds=rounds,
        evaluate_fn=evaluate_with_delay,
        screening_file=SCREENING_FILE,
        search_file=SEARCH_FILE,
        heldout_file=HELDOUT_FILE,
        baseline_search_file=BASELINE_SEARCH,
        baseline_heldout_file=BASELINE_HELDOUT,
        active_harness_file=HARNESS_DIR / "harness.txt",
        candidate_harness_file=HARNESS_DIR / "harness_candidate.txt",
        log_dir=RESULTS_DIR,
        screening_question_count=7,
        min_screening_correct=7,
    )
    if not reports or reports[-1].get("status") == "INTERRUPTED":
        return reports
    shutil.copyfile(HARNESS_DIR / "harness.txt", selected_snapshot)
    evaluate_final_test_pair(
        baseline_snapshot,
        selected_snapshot,
        run_id,
        delay_seconds,
    )
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("baseline", "experiment"),
        help="baseline evaluates the active harness; experiment evaluates candidates.",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()

    if args.mode == "baseline":
        print(evaluate_baselines(delay_seconds=args.delay))
    else:
        print(run_mmlu_pro_experiment(rounds=args.rounds, delay_seconds=args.delay))


if __name__ == "__main__":
    main()
