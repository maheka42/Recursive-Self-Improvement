"""MMLU-Pro Math and Physics experiment controller."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from groq import Groq

from src.paths import DATA_DIR, HARNESS_DIR, LOG_DIR
from src.runner import evaluate

load_dotenv(PROJECT_ROOT / ".env")

CATEGORIES = ("math", "physics")
SPLITS = ("search", "validation", "final_test")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def accuracy(records):
    valid = [row for row in records if row.get("api_error") is None]
    correct = sum(bool(row.get("correct")) for row in valid)
    return {
        "correct": correct,
        "valid_evaluations": len(valid),
        "total": len(records),
        "accuracy": (100 * correct / len(valid)) if valid else 0.0,
    }


def dataset_paths(category, root=None):
    data_dir = Path(root) if root else DATA_DIR / f"mmlu_pro_{category}"
    return {split: data_dir / f"{split}.jsonl" for split in SPLITS}


def evaluate_splits(category, harness, run_dir, variant="baseline", delay=1.0):
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = dataset_paths(category)
    reports = {}
    for split in SPLITS:
        name = f"{category}_{variant}_{split}"
        reports[split] = evaluate(
            paths[split],
            name,
            harness,
            run_dir / f"{name}.jsonl",
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=run_dir / f"{name}_invalid.jsonl",
            api_error_output=run_dir / f"{name}_api_errors.jsonl",
        )
    return reports


def get_model():
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")
    if not api_key or not model:
        raise RuntimeError("GROQ_API_KEY and GROQ_MODEL must be configured.")
    return Groq(api_key=api_key), model


def load_search_failures(result_file):
    return [row for row in read_jsonl(result_file) if not row.get("correct")]


def load_sim_memory(category):
    path = LOG_DIR / "mmlu_pro_sim_memory.jsonl"
    return [row for row in read_jsonl(path) if row.get("dataset") == category]


def append_sim_memory(record):
    path = LOG_DIR / "mmlu_pro_sim_memory.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_edit(current_harness, failures, category, round_number, use_sim):
    client, model = get_model()
    memory = load_sim_memory(category) if use_sim else []
    failure_text = json.dumps([
        {
            "problem": row.get("question"),
            "expected": row.get("expected"),
            "response": row.get("response", "")[:4000],
            "predicted": row.get("predicted"),
        }
        for row in failures[:30]
    ], ensure_ascii=False, indent=2)
    memory_text = json.dumps(memory[-20:], ensure_ascii=False, indent=2) if memory else "[]"
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": "You improve a multiple-choice answer harness. Return exactly one small general instruction. Never rewrite the harness. Return plain text only."},
            {"role": "user", "content": (
                f"CURRENT HARNESS:\n{current_harness}\n\n"
                f"SEARCH FAILURES ONLY:\n{failure_text}\n\n"
                f"SIM MEMORY (accepted and rejected prior edits):\n{memory_text}\n\n"
                "Propose one concise instruction that is likely to fix search failures."
            )},
        ],
    )
    edit = (response.choices[0].message.content or "").strip()
    if not edit:
        raise ValueError("Revision model returned an empty instruction.")
    if edit in current_harness:
        edit = "Before answering, recheck the selected A-J choice against the question and all options."
    candidate = current_harness.rstrip() + "\n\n" + edit + "\n"
    return edit, candidate, model


def save_harness(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def validation_counts(category, baseline_file, candidate_file):
    baseline = {row["question_id"]: bool(row.get("correct")) for row in read_jsonl(baseline_file)}
    candidate = {row["question_id"]: bool(row.get("correct")) for row in read_jsonl(candidate_file)}
    ids = set(baseline) & set(candidate)
    fixed = sum(baseline[question_id] is False and candidate[question_id] is True for question_id in ids)
    broke = sum(baseline[question_id] is True and candidate[question_id] is False for question_id in ids)
    return fixed, broke, fixed - broke


def run_variant(category, starting_harness, variant, rounds, run_dir, delay):
    active_harness = run_dir / "harness.txt"
    active_text = starting_harness.read_text(encoding="utf-8")
    save_harness(active_harness, active_text)
    baseline = evaluate_splits(category, active_harness, run_dir, variant="baseline", delay=delay)
    version_dir = HARNESS_DIR / "versions"
    version_dir.mkdir(parents=True, exist_ok=True)
    save_harness(version_dir / f"{category}_{variant}_round0.txt", active_text)

    round_reports = []
    use_sim = variant != "no_sim"
    for round_number in range(1, rounds + 1):
        search_file = run_dir / f"{category}_{variant}_round{round_number}_search.jsonl"
        baseline_search_file = run_dir / f"{category}_baseline_search.jsonl"
        search_accuracy = evaluate(
            dataset_paths(category)["search"],
            f"{category}_{variant}_round{round_number}_search",
            active_harness,
            search_file,
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=run_dir / f"{category}_{variant}_round{round_number}_search_invalid.jsonl",
            api_error_output=run_dir / f"{category}_{variant}_round{round_number}_search_api_errors.jsonl",
        )
        failures = load_search_failures(search_file)
        edit, candidate_text, model = generate_edit(
            active_text, failures, category, round_number, use_sim
        )
        candidate_harness = run_dir / f"harness_candidate_round{round_number}.txt"
        save_harness(candidate_harness, candidate_text)

        validation_baseline = run_dir / f"{category}_baseline_validation.jsonl"
        validation_candidate = run_dir / f"{category}_{variant}_round{round_number}_validation.jsonl"
        evaluate(
            dataset_paths(category)["validation"],
            f"{category}_{variant}_round{round_number}_validation_candidate",
            candidate_harness,
            validation_candidate,
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=run_dir / f"{category}_{variant}_round{round_number}_validation_invalid.jsonl",
            api_error_output=run_dir / f"{category}_{variant}_round{round_number}_validation_api_errors.jsonl",
        )
        fixed, broke, diff = validation_counts(category, validation_baseline, validation_candidate)
        accepted = diff >= 6

        if accepted:
            active_text = candidate_text
            save_harness(active_harness, active_text)

        save_harness(version_dir / f"{category}_{variant}_round{round_number}_{'accepted' if accepted else 'rejected'}.txt", candidate_text)
        memory_record = {
            "problem": [row.get("question") for row in failures[:30]],
            "edit": edit,
            "reason": f"Search failures diagnosed from {category} search split.",
            "predicted_fixes": ["Reduced repeated search failures"] if failures else ["No search failures to edit against"],
            "fixed": fixed,
            "broke": broke,
            "accepted": accepted,
            "dataset": category,
            "model": model,
            "round": round_number,
        }
        append_sim_memory(memory_record)

        round_reports.append({
            "round": round_number,
            "search_accuracy": search_accuracy,
            "search_failures": len(failures),
            "edit": edit,
            "wrong_to_right": fixed,
            "right_to_wrong": broke,
            "acceptance_diff": diff,
            "accepted": accepted,
        })

        if not accepted:
            continue

    final_reports = {}
    for split in SPLITS:
        name = f"{category}_{variant}_final_{split}"
        final_reports[split] = evaluate(
            dataset_paths(category)[split],
            name,
            active_harness,
            run_dir / f"{name}.jsonl",
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=run_dir / f"{name}_invalid.jsonl",
            api_error_output=run_dir / f"{name}_api_errors.jsonl",
        )

    return {
        "category": category,
        "variant": variant,
        "baseline": baseline,
        "rounds": round_reports,
        "final": final_reports,
    }


def create_demo_splits(count=10):
    demo_root = DATA_DIR / "mmlu_pro_demo"
    for category in CATEGORIES:
        source = DATA_DIR / f"mmlu_pro_{category}"
        target = demo_root / category
        target.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            rows = read_jsonl(source / f"{split}.jsonl")[:count]
            write_jsonl(target / f"{split}.jsonl", rows)
    return demo_root


def run_demo(delay=1.0):
    demo_root = create_demo_splits(10)
    starting = HARNESS_DIR / "harness.txt"
    report = {"mode": "demo", "questions_per_split": 10, "rounds": 1, "datasets": {}}
    demo_report_path = LOG_DIR / "mmlu_pro_demo_report.json"
    for category in CATEGORIES:
        run_dir = LOG_DIR / "mmlu_pro_demo" / category
        run_dir.mkdir(parents=True, exist_ok=True)
        original_paths = DATA_DIR
        globals()["DATASET_ROOT"] = demo_root / category
        report["datasets"][category] = run_variant_demo(category, starting, run_dir, delay)
    demo_report_path.parent.mkdir(parents=True, exist_ok=True)
    demo_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_variant_demo(category, starting_harness, run_dir, delay):
    active_harness = run_dir / "harness.txt"
    shutil.copy2(starting_harness, active_harness)
    baselines = {}
    for split in SPLITS:
        baselines[split] = evaluate(
            DATA_DIR / "mmlu_pro_demo" / category / f"{split}.jsonl",
            f"demo_{category}_baseline_{split}",
            active_harness,
            run_dir / f"demo_{category}_baseline_{split}.jsonl",
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
        )

    search_file = run_dir / f"demo_{category}_candidate_search.jsonl"
    candidate_search_accuracy = evaluate(
        DATA_DIR / "mmlu_pro_demo" / category / "search.jsonl",
        f"demo_{category}_candidate_search",
        active_harness,
        search_file,
        delay_seconds=delay,
        stop_on_api_error=True,
        max_retries=0,
    )
    failures = load_search_failures(search_file)
    edit, candidate_text, model = generate_edit(
        active_harness.read_text(encoding="utf-8"), failures, category, 1, True
    )
    candidate_harness = run_dir / "harness_candidate.txt"
    save_harness(candidate_harness, candidate_text)

    candidate_validation_file = run_dir / f"demo_{category}_candidate_validation.jsonl"
    evaluate(
        DATA_DIR / "mmlu_pro_demo" / category / "validation.jsonl",
        f"demo_{category}_candidate_validation",
        candidate_harness,
        candidate_validation_file,
        delay_seconds=delay,
        stop_on_api_error=True,
        max_retries=0,
    )

    baseline_validation_file = run_dir / f"demo_{category}_baseline_validation.jsonl"
    fixed, broke, diff = validation_counts(category, baseline_validation_file, candidate_validation_file)
    accepted = diff >= 6
    if accepted:
        save_harness(active_harness, candidate_text)

    append_sim_memory({
        "problem": [row.get("question") for row in failures[:30]],
        "edit": edit,
        "reason": f"Demo search failures for {category}.",
        "predicted_fixes": ["Reduced repeated demo search failures"],
        "fixed": fixed,
        "broke": broke,
        "accepted": accepted,
        "dataset": category,
        "model": model,
        "round": 1,
    })
    return {
        "baseline": baselines,
        "candidate_search_accuracy": candidate_search_accuracy,
        "fixed": fixed,
        "broke": broke,
        "acceptance_diff": diff,
        "accepted": accepted,
    }


def run_full(delay=1.0):
    starting = HARNESS_DIR / "harness.txt"
    report = {"mode": "full", "baselines": {}, "math": {}, "physics": {}}

    for category in CATEGORIES:
        base_dir = LOG_DIR / "mmlu_pro_full" / category
        baseline_variant = run_variant(category, starting, "baseline", 0, base_dir / "baseline", delay)
        report["baselines"][category] = {
            "search": baseline_variant["baseline"].get("search"),
            "validation": baseline_variant["baseline"].get("validation"),
            "final_test": baseline_variant["baseline"].get("final_test"),
        }

    report["math"] = run_variant("math", starting, "sim", 3, LOG_DIR / "mmlu_pro_full" / "math" / "sim", delay)
    report["physics"] = {
        "with_sim": run_variant("physics", starting, "sim", 3, LOG_DIR / "mmlu_pro_full" / "physics" / "sim", delay),
        "without_sim": run_variant("physics", starting, "no_sim", 3, LOG_DIR / "mmlu_pro_full" / "physics" / "no_sim", delay),
    }

    report_path = LOG_DIR / "mmlu_pro_full_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("demo", "full"))
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()
    report = run_demo(args.delay) if args.mode == "demo" else run_full(args.delay)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
