
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment_config import get_acceptance_threshold
from src.paths import DATA_DIR, HARNESS_DIR, LOG_DIR, project_path
from src.runner import evaluate


BASELINE_SEARCH_FILE = LOG_DIR / "search_baseline.jsonl"
BASELINE_HELDOUT_FILE = LOG_DIR / "heldout_baseline.jsonl"
CANDIDATE_SEARCH_FILE = LOG_DIR / "search_candidate_eval.jsonl"
CANDIDATE_HELDOUT_FILE = LOG_DIR / "heldout_candidate_eval.jsonl"


def read_results(filename):
    path = project_path(filename)
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_results(filename, expected_count):
    records = read_results(filename)

    if len(records) != expected_count:
        raise ValueError(
            f"Incomplete evaluation: expected {expected_count}, "
            f"got {len(records)}"
        )

    question_ids = set()
    expected_ids = set(range(1, expected_count + 1))
    for record in records:
        question_id = record.get("question_id")
        if question_id not in expected_ids:
            raise ValueError(f"Unexpected question ID: {question_id}")
        if question_id in question_ids:
            raise ValueError(f"Duplicate question ID: {question_id}")
        question_ids.add(question_id)
        if record["error"] is not None:
            raise ValueError(
                f"API error in question {record['question_id']}: "
                f"{record['error']}"
            )

        if record["expected"] is None or record["predicted"] is None:
            raise ValueError(
                f"Missing answer in question {record['question_id']}"
            )
        if not isinstance(record.get("correct"), bool):
            raise ValueError(f"Missing correctness value in question {record['question_id']}")

    if question_ids != expected_ids:
        raise ValueError("Evaluation is missing one or more expected question IDs.")

    return records


def calculate_accuracy(records):
    if not records:
        raise ValueError("Cannot calculate accuracy for an empty evaluation.")
    correct = sum(record["correct"] for record in records)
    return correct / len(records) * 100


def transition_counts(baseline_records, candidate_records):
    baseline = {row["question_id"]: row for row in baseline_records}
    candidate = {row["question_id"]: row for row in candidate_records}
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("Baseline and candidate must have identical question coverage.")
    fixed = sum(
        not baseline[question_id]["correct"] and candidate[question_id]["correct"]
        for question_id in baseline
    )
    broke = sum(
        baseline[question_id]["correct"] and not candidate[question_id]["correct"]
        for question_id in baseline
    )
    return fixed, broke


def accepts_candidate(fixed, broke, threshold=None):
    threshold = get_acceptance_threshold() if threshold is None else threshold
    return fixed - broke >= threshold


def compare_results(
    search_baseline_file,
    heldout_baseline_file,
    search_candidate_file,
    heldout_candidate_file,
    expected_search_count,
    expected_heldout_count,
):
    search_baseline = validate_results(search_baseline_file, expected_search_count)
    heldout_baseline = validate_results(heldout_baseline_file, expected_heldout_count)
    search_candidate = validate_results(search_candidate_file, expected_search_count)
    heldout_candidate = validate_results(heldout_candidate_file, expected_heldout_count)

    scores = {
        "search_baseline": calculate_accuracy(search_baseline),
        "search_candidate": calculate_accuracy(search_candidate),
        "heldout_baseline": calculate_accuracy(heldout_baseline),
        "heldout_candidate": calculate_accuracy(heldout_candidate),
    }
    fixed, broke = transition_counts(heldout_baseline, heldout_candidate)
    threshold = get_acceptance_threshold()
    scores.update({
        "fixed": fixed,
        "broke": broke,
        "acceptance_diff": fixed - broke,
        "acceptance_threshold": threshold,
        "accepted": accepts_candidate(fixed, broke, threshold),
    })
    return scores


def promote_candidate(scores, candidate_path=None, active_path=None):
    if not scores or not scores.get("accepted"):
        raise ValueError("Candidate promotion requires accepted evaluation scores.")
    candidate_path = project_path(candidate_path or HARNESS_DIR / "harness_candidate.txt")
    active_path = project_path(active_path or HARNESS_DIR / "harness.txt")
    shutil.copyfile(candidate_path, active_path)


def evaluate_and_compare(
    search_baseline_file=BASELINE_SEARCH_FILE,
    heldout_baseline_file=BASELINE_HELDOUT_FILE,
    search_candidate_file=CANDIDATE_SEARCH_FILE,
    heldout_candidate_file=CANDIDATE_HELDOUT_FILE,
    search_dataset=DATA_DIR / "search.jsonl",
    heldout_dataset=DATA_DIR / "heldout.jsonl",
    candidate_harness=HARNESS_DIR / "harness_candidate.txt",
):
    evaluate(search_dataset, "SEARCH_CANDIDATE", candidate_harness, search_candidate_file)
    evaluate(heldout_dataset, "HELDOUT_CANDIDATE", candidate_harness, heldout_candidate_file)
    scores = compare_results(
        search_baseline_file,
        heldout_baseline_file,
        search_candidate_file,
        heldout_candidate_file,
        len(read_results(search_dataset)),
        len(read_results(heldout_dataset)),
    )
    return scores


def main():
    print("Evaluating candidate harness...")
    scores = evaluate_and_compare()
    if scores["accepted"]:
        promote_candidate(scores)
        print("\nCANDIDATE ACCEPTED; active harness updated.")
    else:
        print("\nCANDIDATE REJECTED; active harness remains unchanged.")

    for label, score in scores.items():
        print(f"{label}: {score}")

    report_path = LOG_DIR / "candidate_evaluation.json"
    report_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"Results saved to {report_path}")


if __name__ == "__main__":
    main()
