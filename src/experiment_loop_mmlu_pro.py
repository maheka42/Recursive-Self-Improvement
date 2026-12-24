"""MMLU-Pro Math baseline and candidate experiment entry point.

Run baseline and candidate evaluation explicitly; both commands make model API calls.
Dataset preparation/validation are separate offline commands.
"""
import argparse
import sys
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
SCREENING_FILE = DATASET_DIR / "screening.jsonl"
BASELINE_SEARCH = RESULTS_DIR / "search_baseline.jsonl"
BASELINE_HELDOUT = RESULTS_DIR / "heldout_baseline.jsonl"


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
    if not BASELINE_SEARCH.exists() or not BASELINE_HELDOUT.exists():
        raise FileNotFoundError(
            "Baseline files are missing. Run this module with --baseline first."
        )

    def evaluate_with_delay(dataset, run_name, harness, output):
        return evaluate(
            dataset, run_name, harness, output, delay_seconds=delay_seconds,
            stop_on_api_error=True, max_retries=0,
        )

    return run_experiment(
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
