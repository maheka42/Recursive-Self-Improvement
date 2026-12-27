"""Run the clean-data acceptance loop using cached predictions only."""

import json
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clean_dataset import build_clean_datasets, read_jsonl, replay_clean_baseline, write_jsonl
from src.experiment_loop import run_experiment
from src.paths import DATA_DIR, HARNESS_DIR, LOG_DIR
from src.runner import evaluate


def run_clean_replay(data_dir=DATA_DIR, log_dir=LOG_DIR, harness_dir=HARNESS_DIR):
    data_dir = Path(data_dir)
    log_dir = Path(log_dir)
    harness_dir = Path(harness_dir)
    counts = build_clean_datasets(data_dir=data_dir)
    output_dir = log_dir / "clean_experiments"
    output_dir.mkdir(parents=True, exist_ok=True)
    search_baseline = output_dir / "search_active_baseline_replay.jsonl"
    heldout_baseline = output_dir / "heldout_active_baseline_replay.jsonl"
    search_records = replay_clean_baseline(
        data_dir / "search_clean.jsonl",
        log_dir / "search_baseline.jsonl",
        search_baseline,
    )
    heldout_records = replay_clean_baseline(
        data_dir / "heldout_clean.jsonl",
        log_dir / "heldout_baseline.jsonl",
        heldout_baseline,
    )
    by_question = {
        "search": {" ".join(row["question"].split()).casefold(): row for row in search_records},
        "heldout": {" ".join(row["question"].split()).casefold(): row for row in heldout_records},
    }

    def replay_evaluate(dataset_file, run_name, harness_file, output_file):
        dataset_rows = read_jsonl(dataset_file)
        source_name = "heldout" if "heldout_clean" in Path(dataset_file).name else "search"
        results = []
        for question_id, item in enumerate(dataset_rows, start=1):
            key = " ".join(item["question"].split()).casefold()
            row = by_question[source_name][key]
            results.append({
                **row,
                "run_name": run_name,
                "question_id": question_id,
                "predicted_text": None,
                "evaluation_mode": "mocked_identity_replay",
            })
        write_jsonl(output_file, results)

    rounds = run_experiment(
        rounds=1,
        evaluate_fn=replay_evaluate,
        screening_file=data_dir / "search_clean_screening.jsonl",
        search_file=data_dir / "search_clean.jsonl",
        heldout_file=data_dir / "heldout_clean.jsonl",
        baseline_search_file=search_baseline,
        baseline_heldout_file=heldout_baseline,
        active_harness_file=harness_dir / "harness.txt",
        candidate_harness_file=harness_dir / "harness_candidate.txt",
        log_dir=output_dir,
    )
    run_id = rounds[0]["run_id"]
    summary = {
        "mode": "offline_cached_prediction_replay",
        "candidate_prompt_evaluated": False,
        "note": "Candidate stages replay active-baseline predictions as an identity mock; this validates gates only and is not candidate performance evidence.",
        "clean_counts": counts,
        "search_baseline": {"correct": sum(bool(row["correct"]) for row in search_records), "total": len(search_records)},
        "heldout_baseline": {"correct": sum(bool(row["correct"]) for row in heldout_records), "total": len(heldout_records)},
        "rounds": rounds,
    }
    summary_path = output_dir / f"offline_replay_summary_{run_id}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_clean_live(delay_seconds=1.0, output_dir=None):
    search_dataset = DATA_DIR / "search_clean.jsonl"
    heldout_dataset = DATA_DIR / "heldout_clean.jsonl"
    screening_dataset = DATA_DIR / "search_clean_screening.jsonl"
    search_baseline = LOG_DIR / "clean_experiments" / "search_active_baseline_replay.jsonl"
    heldout_baseline = LOG_DIR / "clean_experiments" / "heldout_active_baseline_replay.jsonl"
    required_files = (
        search_dataset,
        heldout_dataset,
        screening_dataset,
        search_baseline,
        heldout_baseline,
        HARNESS_DIR / "harness_candidate.txt",
    )
    missing = [path for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Clean live evaluation requires existing clean datasets and cached baselines; missing: "
            + ", ".join(str(path) for path in missing)
        )

    output_dir = Path(output_dir) if output_dir else LOG_DIR / "clean_experiments"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]

    def live_evaluate(dataset_file, run_name, harness_file, output_file):
        return evaluate(
            dataset_file,
            run_name,
            harness_file,
            output_file,
            delay_seconds=delay_seconds,
            stop_on_api_error=True,
            max_retries=0,
        )

    rounds = run_experiment(
        rounds=1,
        evaluate_fn=live_evaluate,
        screening_file=screening_dataset,
        search_file=search_dataset,
        heldout_file=heldout_dataset,
        baseline_search_file=search_baseline,
        baseline_heldout_file=heldout_baseline,
        active_harness_file=HARNESS_DIR / "harness.txt",
        candidate_harness_file=HARNESS_DIR / "harness_candidate.txt",
        log_dir=output_dir,
    )
    round_report = rounds[0]
    actual_requests = {}
    for stage in ("screening", "search", "heldout"):
        result_path = output_dir / f"round1_{round_report['run_id']}_{stage}.jsonl"
        actual_requests[stage] = len(read_jsonl(result_path)) if result_path.exists() else 0

    search_baseline_rows = read_jsonl(search_baseline)
    search_baseline_correct = sum(bool(row["correct"]) for row in search_baseline_rows)
    search_count = len(read_jsonl(search_dataset))
    summary = {
        "mode": "live_candidate_evaluation",
        "candidate_prompt_evaluated": True,
        "candidate_harness": str(HARNESS_DIR / "harness_candidate.txt"),
        "active_harness": str(HARNESS_DIR / "harness.txt"),
        "search_dataset": str(search_dataset),
        "heldout_dataset": str(heldout_dataset),
        "screening_dataset": str(screening_dataset),
        "status": round_report["status"],
        "actual_api_requests_by_stage": actual_requests,
        "actual_api_requests_total": sum(actual_requests.values()),
        "request_plan_without_api_errors": {
            "screening": len(read_jsonl(screening_dataset)),
            "search_if_screening_passes": search_count,
            "heldout": 0 if search_baseline_correct == search_count else "only after strict search improvement",
            "maximum_requests": len(read_jsonl(screening_dataset)) + search_count,
        },
        "search_baseline": {
            "correct": search_baseline_correct,
            "total": search_count,
        },
        "round": round_report,
    }
    summary_path = output_dir / f"live_candidate_summary_{round_report['run_id']}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Make one candidate evaluation using the configured model API.",
    )
    parser.add_argument("--delay-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if args.live:
        run_clean_live(delay_seconds=args.delay_seconds)
    else:
        run_clean_replay()