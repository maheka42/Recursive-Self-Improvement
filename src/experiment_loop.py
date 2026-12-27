
"""Screen, evaluate, and conditionally promote harness candidates."""

import json
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_candidate import promote_candidate, transition_counts, validate_results
from src.experiment_config import get_acceptance_threshold
from src.paths import DATA_DIR, HARNESS_DIR, LOG_DIR, project_path
from src.runner import evaluate


TOTAL_ROUNDS = 3
MIN_SCREENING_CORRECT = 7
SCREENING_FILE = DATA_DIR / "search_7.jsonl"
SCREENING_QUESTION_COUNT = 7
BASELINE_SEARCH_FILE = LOG_DIR / "search_baseline.jsonl"
BASELINE_HELDOUT_FILE = LOG_DIR / "heldout_baseline.jsonl"
ACTIVE_HARNESS_FILE = HARNESS_DIR / "harness.txt"
CANDIDATE_HARNESS_FILE = HARNESS_DIR / "harness_candidate.txt"


def read_jsonl(filename):
    path = project_path(filename)
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_report(path, data):
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def revise_candidate():
    from src.reviser import generate_candidate

    return generate_candidate()


def analyze_round_failures(filename):
    from src.failure_logger import analyze_failures

    return analyze_failures([filename])


def diagnose_failures():
    from src.diagnosis_agent import main as run_diagnosis

    return run_diagnosis()


def evaluate_stage(evaluate_fn, dataset, run_name, candidate_harness, output_file, expected_count):
    try:
        evaluate_fn(dataset, run_name, candidate_harness, output_file)
        records = read_jsonl(output_file)
        if len(records) != expected_count:
            raise ValueError(f"Expected {expected_count} records, got {len(records)}")
        expected_ids = set(range(1, expected_count + 1))
        actual_ids = {row.get("question_id") for row in records}
        if actual_ids != expected_ids:
            raise ValueError("Result question IDs are missing, duplicated, or out of range")
        for row in records:
            if row.get("error") is not None:
                raise ValueError(f"API error for question {row['question_id']}: {row['error']}")
            if row.get("expected") is None or row.get("predicted") is None:
                raise ValueError(f"Missing answer for question {row['question_id']}")
        return records, None
    except Exception as error:
        return None, str(error)


def correct_count(records):
    return sum(bool(row.get("correct")) for row in records)


def run_experiment(
    rounds=TOTAL_ROUNDS,
    evaluate_fn=evaluate,
    candidate_factory=None,
    screening_file=SCREENING_FILE,
    search_file=DATA_DIR / "search.jsonl",
    heldout_file=DATA_DIR / "heldout.jsonl",
    baseline_search_file=BASELINE_SEARCH_FILE,
    baseline_heldout_file=BASELINE_HELDOUT_FILE,
    active_harness_file=ACTIVE_HARNESS_FILE,
    candidate_harness_file=CANDIDATE_HARNESS_FILE,
    log_dir=LOG_DIR,
    failure_analysis_fn=None,
    diagnosis_fn=None,
    screening_question_count=SCREENING_QUESTION_COUNT,
    min_screening_correct=None,
):
    candidate_factory = candidate_factory or revise_candidate
    failure_analysis_fn = failure_analysis_fn or analyze_round_failures
    diagnosis_fn = diagnosis_fn or diagnose_failures
    screening_count = len(read_jsonl(screening_file))
    search_count = len(read_jsonl(search_file))
    heldout_count = len(read_jsonl(heldout_file))
    if screening_count != screening_question_count:
        raise ValueError(
            f"Screening dataset must contain {screening_question_count} records"
        )
    required_screening_correct = (
        min_screening_correct
        if min_screening_correct is not None
        else screening_question_count
    )
    if not 1 <= required_screening_correct <= screening_question_count:
        raise ValueError("min_screening_correct must be within the screening dataset size.")

    baseline_search = validate_results(baseline_search_file, search_count)
    baseline_heldout = validate_results(baseline_heldout_file, heldout_count)
    baseline_search_correct = correct_count(baseline_search)
    baseline_heldout_correct = correct_count(baseline_heldout)
    required_search_correct = baseline_search_correct + 1

    round_reports = []
    run_id = uuid.uuid4().hex[:12]

    for round_number in range(1, rounds + 1):
        screen_output = project_path(log_dir) / f"round{round_number}_{run_id}_screening.jsonl"
        screen_records, interruption = evaluate_stage(
            evaluate_fn,
            screening_file,
            f"ROUND_{round_number}_SCREENING",
            candidate_harness_file,
            screen_output,
            SCREENING_QUESTION_COUNT,
        )
        report = {
            "round": round_number,
            "status": "INTERRUPTED" if interruption else "REJECTED",
            "screening_correct": correct_count(screen_records) if screen_records else None,
            "screening_total": screening_count,
            "screening_passed": False,
            "search_candidate_correct": None,
            "search_candidate_total": None,
            "search_candidate_accuracy": None,
            "heldout_candidate_correct": None,
            "heldout_candidate_total": None,
            "heldout_candidate_accuracy": None,
            "accepted": False,
            "promoted": False,
        }
        failure_source = screen_output

        if interruption:
            report["interruption_stage"] = "screening"
            report["interruption_reason"] = interruption
        else:
            report["screening_passed"] = (
                report["screening_correct"] >= required_screening_correct
            )

        if not interruption and report["screening_passed"]:
            search_output = project_path(log_dir) / f"round{round_number}_{run_id}_search.jsonl"
            search_records, interruption = evaluate_stage(
                evaluate_fn,
                search_file,
                f"ROUND_{round_number}_SEARCH_CANDIDATE",
                candidate_harness_file,
                search_output,
                search_count,
            )
            failure_source = search_output
            if interruption:
                report["status"] = "INTERRUPTED"
                report["interruption_stage"] = "search"
                report["interruption_reason"] = interruption
            else:
                search_correct = correct_count(search_records)
                report["search_candidate_correct"] = search_correct
                report["search_candidate_total"] = search_count
                report["search_candidate_accuracy"] = search_correct / search_count * 100
                report["search_baseline_correct"] = baseline_search_correct
                if search_correct < required_search_correct:
                    report["status"] = "REJECTED"
                    report["rejection_reason"] = "Search accuracy did not strictly exceed its baseline"
                else:
                    heldout_output = project_path(log_dir) / f"round{round_number}_{run_id}_heldout.jsonl"
                    heldout_records, interruption = evaluate_stage(
                        evaluate_fn,
                        heldout_file,
                        f"ROUND_{round_number}_HELDOUT_CANDIDATE",
                        candidate_harness_file,
                        heldout_output,
                        heldout_count,
                    )
                    if interruption:
                        report["status"] = "INTERRUPTED"
                        report["interruption_stage"] = "heldout"
                        report["interruption_reason"] = interruption
                    else:
                        heldout_correct = correct_count(heldout_records)
                        report["heldout_candidate_correct"] = heldout_correct
                        report["heldout_candidate_total"] = heldout_count
                        report["heldout_candidate_accuracy"] = heldout_correct / heldout_count * 100
                        report["heldout_baseline_correct"] = baseline_heldout_correct
                        fixed, broke = transition_counts(baseline_heldout, heldout_records)
                        threshold = get_acceptance_threshold()
                        report["fixed"] = fixed
                        report["broke"] = broke
                        report["acceptance_diff"] = fixed - broke
                        report["acceptance_threshold"] = threshold
                        report["accepted"] = fixed - broke >= threshold
                        report["status"] = "ACCEPTED" if report["accepted"] else "REJECTED"
                        if report["accepted"]:
                            scores = {
                                "accepted": True,
                                "search_baseline": baseline_search_correct / search_count * 100,
                                "search_candidate": report["search_candidate_accuracy"],
                                "heldout_baseline": baseline_heldout_correct / heldout_count * 100,
                                "heldout_candidate": report["heldout_candidate_accuracy"],
                            }
                            promote_candidate(scores, candidate_harness_file, active_harness_file)
                            report["promoted"] = True

        round_reports.append(report)
        report["run_id"] = run_id
        write_report(project_path(log_dir) / f"round{round_number}_{run_id}_results.json", report)

        if report["status"] == "INTERRUPTED" or report["accepted"]:
            break

        if round_number < rounds:
            failure_analysis_fn(failure_source)
            diagnosis_fn()
            candidate_factory()

    write_report(project_path(log_dir) / f"experiment_report_{run_id}.json", {
        "total_rounds_configured": rounds,
        "run_id": run_id,
        "rounds": round_reports,
        "accepted_rounds": sum(row["accepted"] for row in round_reports),
        "active_harness": str(project_path(active_harness_file)),
        "candidate_harness": str(project_path(candidate_harness_file)),
    })
    return round_reports


def main():
    reports = run_experiment()
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
