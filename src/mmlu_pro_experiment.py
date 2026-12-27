"""MMLU-Pro Math and Physics experiment controller."""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from src.experiment_config import get_acceptance_threshold
from src import model_config

from src.paths import DATA_DIR, HARNESS_DIR, LOG_DIR
from src.runner import evaluate
from src.validate_mmlu_pro import validate_category

load_dotenv(PROJECT_ROOT / ".env")

CATEGORIES = ("math", "physics")
SPLITS = ("search", "validation", "final_test")


class IncompleteValidationError(ValueError):
    def __init__(self, coverage):
        self.coverage = coverage
        super().__init__("Validation coverage is incomplete; the round is inconclusive.")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_json(path):
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_valid_complete_row(row):
    return (
        isinstance(row, dict)
        and row.get("error") is None
        and row.get("predicted") is not None
        and row.get("expected") is not None
    )


def accuracy(records, expected_count=None):
    api_errors = sum(
        row.get("error_type") == "api_error"
        or (row.get("error_type") is None and row.get("error") is not None)
        for row in records
    )
    incomplete = sum(row.get("error_type") == "incomplete_response" for row in records)
    valid = [row for row in records if is_valid_complete_row(row)]
    invalid = sum(
        row.get("predicted") is None
        and row.get("error_type") != "api_error"
        and not (row.get("error_type") is None and row.get("error") is not None)
        for row in records
    )
    correct = sum(bool(row.get("correct")) for row in valid)
    total = expected_count if expected_count is not None else len(records)
    return {
        "correct": correct,
        "valid_evaluations": len(valid),
        "invalid_evaluations": invalid,
        "api_error_evaluations": api_errors,
        "incomplete_evaluations": incomplete,
        "total": total,
        "record_count": len(records),
        "accuracy": 100 * correct / total if total else 0.0,
    }


def dataset_paths(category, root=None):
    data_dir = Path(root) if root else DATA_DIR / f"mmlu_pro_{category}"
    return {split: data_dir / f"{split}.jsonl" for split in SPLITS}


def experiment_dataset_paths(category, snapshot_root=None):
    if snapshot_root is None:
        return dataset_paths(category)
    return dataset_paths(category, Path(snapshot_root) / f"mmlu_pro_{category}")


def validate_experiment_datasets(snapshot_root=None):
    """Validate all three splits and their manifests before any model calls."""
    summaries = {}
    for category in CATEGORIES:
        category_root = (
            Path(snapshot_root) / f"mmlu_pro_{category}"
            if snapshot_root is not None
            else DATA_DIR / f"mmlu_pro_{category}"
        )
        v2_manifest = category_root / "dataset_manifest.v2.json"
        manifest_path = v2_manifest if v2_manifest.is_file() else None
        summaries[category] = validate_category(
            category,
            root=category_root,
            expected_count=100,
            manifest_path=manifest_path,
        )
    return summaries


def evaluate_splits(
    category, harness, run_dir, variant="baseline", delay=1.0,
    experiment_id=None, run_id=None, snapshot_root=None,
):
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = experiment_dataset_paths(category, snapshot_root)
    reports = {}
    for split in ("search", "validation"):
        name = f"{category}_{variant}_{split}"
        result_path = run_dir / f"{name}.jsonl"
        evaluate(
            paths[split],
            name,
            harness,
            result_path,
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=run_dir / f"{name}_invalid.jsonl",
            api_error_output=run_dir / f"{name}_api_errors.jsonl",
            experiment_id=experiment_id,
            run_id=run_id,
        )
        reports[split] = accuracy(
            read_jsonl(result_path),
            expected_count=len(read_jsonl(paths[split])),
        )
    return reports


def get_model():
    config = model_config.get_model_config()
    return model_config.get_client(), config["model"]


def load_search_failures(result_file):
    return [
        row for row in read_jsonl(result_file)
        if is_valid_complete_row(row) and not row.get("correct")
    ]


def sim_memory_path(experiment_id):
    return LOG_DIR / "sim_memory" / f"{experiment_id}.jsonl"


def load_sim_memory(category, variant, experiment_id):
    if not experiment_id:
        return []
    path = sim_memory_path(experiment_id)
    records = read_jsonl(path)
    return [
        row for row in records
        if row.get("experiment_id") == experiment_id
        and row.get("dataset") == category
        and row.get("variant") == variant
        and row.get("accepted") in (True, False)
    ]


def relevant_sim_memory(records, failures, limit=20):
    stop_words = {"the", "and", "for", "with", "from", "what", "which", "that", "this"}
    query = {
        token
        for failure in failures
        for token in re.findall(r"[a-z0-9]+", str(failure.get("question", "")).casefold())
        if len(token) >= 3 and token not in stop_words
    }
    if not query:
        return []
    ranked = []
    for index, record in enumerate(records):
        prior_problem = " ".join(str(value) for value in record.get("problem", []))
        prior_text = prior_problem + " " + str(record.get("edit", ""))
        prior_tokens = set(re.findall(r"[a-z0-9]+", prior_text.casefold()))
        score = len(query & prior_tokens)
        if score:
            ranked.append((score, index, record))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [record for _, _, record in ranked[:limit]]


def append_sim_memory(record, experiment_id):
    path = sim_memory_path(experiment_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    if record.get("run_id") is not None and record.get("round") is not None:
        already_saved = any(
            existing.get("run_id") == record["run_id"]
            and existing.get("round") == record["round"]
            and existing.get("dataset") == record.get("dataset")
            and existing.get("variant") == record.get("variant")
            for existing in read_jsonl(path)
        )
        if already_saved:
            return
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_edit(
    current_harness, failures, category, round_number, use_sim,
    experiment_id=None,
):
    client, model = get_model()
    memory = (
        relevant_sim_memory(
            load_sim_memory(category, "sim", experiment_id), failures
        )
        if use_sim
        else []
    )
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


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_validation_coverage(records, expected_ids):
    rows_by_id = {}
    duplicate_ids = set()
    invalid_predictions = set()
    api_errors = set()
    unexpected_ids = set()
    for row in records:
        question_id = row.get("question_id")
        if question_id not in expected_ids:
            unexpected_ids.add(question_id)
            continue
        if question_id in rows_by_id:
            duplicate_ids.add(question_id)
        rows_by_id[question_id] = row
        error_type = row.get("error_type")
        if error_type == "api_error" or (error_type is None and row.get("error") is not None):
            api_errors.add(question_id)
        elif row.get("predicted") is None or row.get("expected") is None:
            invalid_predictions.add(question_id)
        elif not isinstance(row.get("correct"), bool):
            invalid_predictions.add(question_id)

    missing_ids = expected_ids - set(rows_by_id)
    return {
        "expected": len(expected_ids),
        "missing_predictions": len(missing_ids),
        "invalid_predictions": len(invalid_predictions),
        "api_errors": len(api_errors),
        "duplicate_question_ids": len(duplicate_ids),
        "unexpected_question_ids": len(unexpected_ids),
        "missing_question_ids": sorted(missing_ids),
        "invalid_question_ids": sorted(invalid_predictions),
        "api_error_question_ids": sorted(api_errors),
        "duplicate_ids": sorted(duplicate_ids),
        "unexpected_ids": sorted(unexpected_ids, key=str),
        "rows_by_id": rows_by_id,
    }


def has_complete_coverage(records, expected_count):
    expected_ids = set(range(1, expected_count + 1))
    coverage = summarize_validation_coverage(records, expected_ids)
    complete = not any(coverage[key] for key in (
        "missing_predictions", "invalid_predictions", "api_errors",
        "duplicate_question_ids", "unexpected_question_ids",
    ))
    return complete, {key: value for key, value in coverage.items() if key != "rows_by_id"}


def validation_counts(category, baseline_file, candidate_file, expected_ids=None):
    if expected_ids is None:
        expected_ids = set(range(1, len(read_jsonl(dataset_paths(category)["validation"])) + 1))
    baseline_records = read_jsonl(baseline_file)
    candidate_records = read_jsonl(candidate_file)
    baseline_coverage = summarize_validation_coverage(baseline_records, expected_ids)
    candidate_coverage = summarize_validation_coverage(candidate_records, expected_ids)
    coverage = {"baseline": baseline_coverage, "candidate": candidate_coverage}
    coverage_complete = all(
        not result[key]
        for result in (baseline_coverage, candidate_coverage)
        for key in (
            "missing_predictions", "invalid_predictions", "api_errors",
            "duplicate_question_ids", "unexpected_question_ids",
        )
    )
    if not coverage_complete:
        for result in coverage.values():
            result.pop("rows_by_id")
        raise IncompleteValidationError(coverage)

    baseline_rows = baseline_coverage["rows_by_id"]
    candidate_rows = candidate_coverage["rows_by_id"]
    ids = expected_ids
    fixed = sum(
        not bool(baseline_rows[question_id].get("correct"))
        and bool(candidate_rows[question_id].get("correct"))
        for question_id in ids
    )
    broke = sum(
        bool(baseline_rows[question_id].get("correct"))
        and not bool(candidate_rows[question_id].get("correct"))
        for question_id in ids
    )
    return fixed, broke, fixed - broke


def run_variant(
    category, starting_harness, variant, rounds, run_dir, delay,
    experiment_id=None, baseline_result_dir=None, run_id=None, resume=False,
    snapshot_root=None,
):
    experiment_id = experiment_id or uuid.uuid4().hex
    state_path = run_dir / "variant_state.json"
    state = read_json(state_path) if resume and state_path.exists() else {}
    run_id = state.get("run_id") or run_id or uuid.uuid4().hex
    active_harness = run_dir / "harness.txt"
    if resume and active_harness.exists():
        active_text = active_harness.read_text(encoding="utf-8")
    else:
        active_text = starting_harness.read_text(encoding="utf-8")
        save_harness(active_harness, active_text)
    state.setdefault("experiment_id", experiment_id)
    state.setdefault("run_id", run_id)
    state.setdefault("category", category)
    state.setdefault("variant", variant)
    state.setdefault("rounds", {})
    write_json(state_path, state)
    if baseline_result_dir is None:
        baseline = evaluate_splits(
            category, active_harness, run_dir, variant="baseline", delay=delay,
            experiment_id=experiment_id, run_id=run_id,
            snapshot_root=snapshot_root,
        )
    else:
        baseline_result_dir = Path(baseline_result_dir)
        baseline = {}
        for split in ("search", "validation"):
            source = baseline_result_dir / f"{category}_baseline_{split}.jsonl"
            target = run_dir / f"{category}_baseline_{split}.jsonl"
            shutil.copyfile(source, target)
            baseline[split] = accuracy(
                read_jsonl(source),
                expected_count=len(read_jsonl(experiment_dataset_paths(category, snapshot_root)[split])),
            )
    version_dir = run_dir / "versions"
    version_dir.mkdir(parents=True, exist_ok=True)
    save_harness(version_dir / f"{category}_{variant}_round0.txt", active_text)

    round_reports = [
        state["rounds"][str(number)]["report"]
        for number in range(1, rounds + 1)
        if state["rounds"].get(str(number), {}).get("status") == "complete"
    ]
    use_sim = variant != "no_sim"
    for round_number in range(1, rounds + 1):
        checkpoint = state["rounds"].get(str(round_number), {})
        if checkpoint.get("status") == "complete":
            continue
        search_file = run_dir / f"{category}_{variant}_round{round_number}_search.jsonl"
        candidate_harness = run_dir / f"harness_candidate_round{round_number}.txt"
        if checkpoint.get("status") in ("candidate_ready", "validation_incomplete"):
            edit = checkpoint["edit"]
            model = checkpoint["model"]
            candidate_text = candidate_harness.read_text(encoding="utf-8")
            search_accuracy = checkpoint["search_accuracy"]
            failures = checkpoint["failures"]
        else:
            search_accuracy = evaluate(
                experiment_dataset_paths(category, snapshot_root)["search"],
                f"{category}_{variant}_round{round_number}_search",
                active_harness,
                search_file,
                delay_seconds=delay,
                stop_on_api_error=True,
                max_retries=0,
                invalid_output=run_dir / f"{category}_{variant}_round{round_number}_search_invalid.jsonl",
                api_error_output=run_dir / f"{category}_{variant}_round{round_number}_search_api_errors.jsonl",
                experiment_id=experiment_id,
                run_id=run_id,
            )
            search_records = read_jsonl(search_file)
            search_ids = set(range(
                1,
                len(read_jsonl(experiment_dataset_paths(category, snapshot_root)["search"])) + 1,
            ))
            search_coverage = summarize_validation_coverage(search_records, search_ids)
            if any(search_coverage[key] for key in (
                "missing_predictions", "invalid_predictions", "api_errors",
                "duplicate_question_ids", "unexpected_question_ids",
            )):
                checkpoint.update({
                    "status": "search_incomplete",
                    "search_accuracy": search_accuracy,
                    "search_coverage": {key: value for key, value in search_coverage.items() if key != "rows_by_id"},
                })
                state["rounds"][str(round_number)] = checkpoint
                write_json(state_path, state)
                return {
                    "category": category, "variant": variant,
                    "experiment_id": experiment_id, "run_id": run_id,
                    "baseline": baseline, "rounds": round_reports,
                    "selected_harness": str(active_harness), "interrupted": True,
                }
            failures = load_search_failures(search_file)
            edit, candidate_text, model = generate_edit(
                active_text, failures, category, round_number, use_sim,
                experiment_id=experiment_id,
            )
            save_harness(candidate_harness, candidate_text)
            checkpoint.update({
                "status": "candidate_ready",
                "edit": edit,
                "model": model,
                "search_accuracy": search_accuracy,
                "failures": failures,
            })
            state["rounds"][str(round_number)] = checkpoint
            write_json(state_path, state)

        validation_baseline = run_dir / f"{category}_baseline_validation.jsonl"
        validation_candidate = run_dir / f"{category}_{variant}_round{round_number}_validation.jsonl"
        evaluate(
            experiment_dataset_paths(category, snapshot_root)["validation"],
            f"{category}_{variant}_round{round_number}_validation_candidate",
            candidate_harness,
            validation_candidate,
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=run_dir / f"{category}_{variant}_round{round_number}_validation_invalid.jsonl",
            api_error_output=run_dir / f"{category}_{variant}_round{round_number}_validation_api_errors.jsonl",
            experiment_id=experiment_id,
            run_id=run_id,
        )
        try:
            expected_validation_ids = set(range(
                1,
                len(read_jsonl(experiment_dataset_paths(category, snapshot_root)["validation"])) + 1,
            ))
            fixed, broke, diff = validation_counts(
                category,
                validation_baseline,
                validation_candidate,
                expected_ids=expected_validation_ids,
            )
            validation_status = "COMPLETE"
            validation_coverage = None
            accepted = diff >= get_acceptance_threshold()
        except IncompleteValidationError as error:
            fixed, broke, diff = 0, 0, 0
            validation_status = "INCONCLUSIVE"
            validation_coverage = error.coverage
            accepted = False
            checkpoint["status"] = "validation_incomplete"
            checkpoint["validation_coverage"] = validation_coverage
            state["rounds"][str(round_number)] = checkpoint
            write_json(state_path, state)
            return {
                "category": category, "variant": variant,
                "experiment_id": experiment_id, "run_id": run_id,
                "baseline": baseline, "rounds": round_reports,
                "selected_harness": str(active_harness), "interrupted": True,
            }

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
            "variant": "sim" if use_sim else "no_sim",
            "model": model,
            "round": round_number,
            "experiment_id": experiment_id,
            "run_id": run_id,
            "status": "accepted" if accepted else "rejected",
        }
        if use_sim and validation_status == "COMPLETE":
            append_sim_memory(memory_record, experiment_id)

        round_reports.append({
            "round": round_number,
            "search_accuracy": search_accuracy,
            "search_failures": len(failures),
            "edit": edit,
            "wrong_to_right": fixed,
            "right_to_wrong": broke,
            "acceptance_diff": diff,
            "accepted": accepted,
            "validation_status": validation_status,
            "validation_coverage": validation_coverage,
            "experiment_id": experiment_id,
            "run_id": run_id,
            "acceptance_threshold": get_acceptance_threshold(),
        })
        checkpoint.update({
            "status": "complete",
            "accepted": accepted,
            "report": round_reports[-1],
        })
        state["rounds"][str(round_number)] = checkpoint
        write_json(state_path, state)

        if not accepted:
            continue

    return {
        "category": category,
        "variant": variant,
        "experiment_id": experiment_id,
        "run_id": run_id,
        "baseline": baseline,
        "rounds": round_reports,
        "selected_harness": str(active_harness),
        "interrupted": False,
    }


def create_demo_splits(count=10, output_root=None):
    demo_root = Path(output_root) if output_root else DATA_DIR / "mmlu_pro_demo"
    for category in CATEGORIES:
        source = DATA_DIR / f"mmlu_pro_{category}"
        target = demo_root / f"mmlu_pro_{category}"
        target.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            rows = read_jsonl(source / f"{split}.jsonl")[:count]
            write_jsonl(target / f"{split}.jsonl", rows)
    return demo_root


def evaluate_final_test_pair(
    category, baseline_harness, selected_harness, dataset_file, run_dir,
    delay, experiment_id, run_id,
):
    expected_count = len(read_jsonl(dataset_file))
    expected_ids = set(range(1, expected_count + 1))
    reports = {}
    for label, harness in (
        ("baseline", baseline_harness),
        ("selected", selected_harness),
    ):
        name = f"{category}_{label}_final_test"
        result_path = run_dir / f"{name}.jsonl"
        evaluate(
            dataset_file,
            name,
            harness,
            result_path,
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=run_dir / f"{name}_invalid.jsonl",
            api_error_output=run_dir / f"{name}_api_errors.jsonl",
            experiment_id=experiment_id,
            run_id=run_id,
        )
        rows = read_jsonl(result_path)
        coverage = summarize_validation_coverage(rows, expected_ids)
        complete = not any(coverage[key] for key in (
            "missing_predictions", "invalid_predictions", "api_errors",
            "duplicate_question_ids", "unexpected_question_ids",
        ))
        reports[label] = {
            **accuracy(rows, expected_count=expected_count),
            "complete_coverage": complete,
            "coverage": {key: value for key, value in coverage.items() if key != "rows_by_id"},
        }
    return reports


def run_demo(delay=1.0):
    experiment_id = uuid.uuid4().hex
    experiment_dir = LOG_DIR / "mmlu_pro_demo_runs" / experiment_id
    demo_root = create_demo_splits(10, experiment_dir / "datasets")
    starting = HARNESS_DIR / "harness.txt"
    starting_text = starting.read_text(encoding="utf-8")
    starting_digest = sha256_file(starting)
    report = {
        "mode": "demo",
        "experiment_id": experiment_id,
        "questions_per_split": 10,
        "rounds": 1,
        "configuration": {
            "provider": "cloudflare",
            "model": os.environ.get("CLOUDFLARE_MODEL") or model_config.DEFAULT_MODEL,
            "acceptance_threshold": get_acceptance_threshold(),
            "starting_harness_sha256": starting_digest,
        },
        "datasets": {},
    }
    for category in CATEGORIES:
        report["datasets"][category] = {
            "sim": run_variant_demo(
                category,
                starting,
                experiment_dir / category / "sim",
                delay,
                "sim",
                demo_root,
                experiment_id,
                uuid.uuid4().hex,
            ),
            "no_sim": run_variant_demo(
                category,
                starting,
                experiment_dir / category / "no_sim",
                delay,
                "no_sim",
                demo_root,
                experiment_id,
                uuid.uuid4().hex,
            ),
        }
    if any(
        variant_report.get("interrupted", False)
        for category_report in report["datasets"].values()
        for variant_report in category_report.values()
    ):
        report["status"] = "interrupted"
        demo_report_path = experiment_dir / "experiment_report.json"
        demo_report_path.parent.mkdir(parents=True, exist_ok=True)
        demo_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report

    for category in CATEGORIES:
        category_report = report["datasets"][category]
        final_dataset = experiment_dataset_paths(category, demo_root)["final_test"]
        baseline_harness = experiment_dir / category / "baseline_harness.txt"
        save_harness(baseline_harness, starting_text)
        for variant in ("sim", "no_sim"):
            selected_harness = Path(category_report[variant]["selected_harness"])
            category_report[variant]["final_test"] = evaluate_final_test_pair(
                category,
                baseline_harness,
                selected_harness,
                final_dataset,
                experiment_dir / category / variant,
                delay,
                experiment_id,
                category_report[variant]["run_id"],
            )
    demo_report_path = experiment_dir / "experiment_report.json"
    demo_report_path.parent.mkdir(parents=True, exist_ok=True)
    demo_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_variant_demo(
    category, starting_harness, run_dir, delay, variant="sim",
    demo_root=None, experiment_id=None, run_id=None,
):
    demo_root = Path(demo_root) if demo_root else DATA_DIR / "mmlu_pro_demo"
    experiment_id = experiment_id or uuid.uuid4().hex
    run_id = run_id or uuid.uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=True)
    active_harness = run_dir / "harness.txt"
    shutil.copy2(starting_harness, active_harness)
    baselines = {}
    for split in ("search", "validation"):
        baseline_path = run_dir / f"demo_{category}_baseline_{split}.jsonl"
        dataset_file = experiment_dataset_paths(category, demo_root)[split]
        evaluate(
            dataset_file,
            f"demo_{category}_baseline_{split}",
            active_harness,
            baseline_path,
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            experiment_id=experiment_id,
            run_id=run_id,
        )
        baselines[split] = accuracy(
            read_jsonl(baseline_path),
            expected_count=len(read_jsonl(dataset_file)),
        )
        complete, coverage = has_complete_coverage(
            read_jsonl(baseline_path), len(read_jsonl(dataset_file))
        )
        if not complete:
            return {
                "experiment_id": experiment_id,
                "run_id": run_id,
                "baseline": baselines,
                "validation_status": "INCONCLUSIVE",
                "interrupted": True,
                "reason": f"Baseline {split} coverage is incomplete.",
                "coverage": {split: coverage},
                "selected_harness": str(active_harness),
            }

    search_file = run_dir / f"demo_{category}_candidate_search.jsonl"
    search_dataset = experiment_dataset_paths(category, demo_root)["search"]
    evaluate(
        search_dataset,
        f"demo_{category}_candidate_search",
        active_harness,
        search_file,
        delay_seconds=delay,
        stop_on_api_error=True,
        max_retries=0,
        experiment_id=experiment_id,
        run_id=run_id,
    )
    candidate_search_accuracy = accuracy(
        read_jsonl(search_file), expected_count=len(read_jsonl(search_dataset))
    )
    search_complete, search_coverage = has_complete_coverage(
        read_jsonl(search_file), len(read_jsonl(search_dataset))
    )
    if not search_complete:
        return {
            "experiment_id": experiment_id,
            "run_id": run_id,
            "baseline": baselines,
            "candidate_search_accuracy": candidate_search_accuracy,
            "validation_status": "INCONCLUSIVE",
            "interrupted": True,
            "reason": "Candidate search coverage is incomplete.",
            "coverage": {"search": search_coverage},
            "selected_harness": str(active_harness),
        }
    failures = load_search_failures(search_file)
    edit, candidate_text, model = generate_edit(
        active_harness.read_text(encoding="utf-8"),
        failures,
        category,
        1,
        variant == "sim",
        experiment_id=experiment_id,
    )
    candidate_harness = run_dir / "harness_candidate.txt"
    save_harness(candidate_harness, candidate_text)

    candidate_validation_file = run_dir / f"demo_{category}_candidate_validation.jsonl"
    validation_dataset = experiment_dataset_paths(category, demo_root)["validation"]
    evaluate(
        validation_dataset,
        f"demo_{category}_candidate_validation",
        candidate_harness,
        candidate_validation_file,
        delay_seconds=delay,
        stop_on_api_error=True,
        max_retries=0,
        experiment_id=experiment_id,
        run_id=run_id,
    )

    baseline_validation_file = run_dir / f"demo_{category}_baseline_validation.jsonl"
    expected_ids = set(range(1, len(read_jsonl(validation_dataset)) + 1))
    validation_status = "COMPLETE"
    validation_coverage = None
    try:
        fixed, broke, diff = validation_counts(
            category,
            baseline_validation_file,
            candidate_validation_file,
            expected_ids=expected_ids,
        )
        accepted = diff >= get_acceptance_threshold()
    except IncompleteValidationError as error:
        fixed, broke, diff = 0, 0, 0
        validation_status = "INCONCLUSIVE"
        validation_coverage = error.coverage
        accepted = False
    if accepted:
        save_harness(active_harness, candidate_text)

    memory_record = {
        "problem": [row.get("question") for row in failures[:30]],
        "edit": edit,
        "reason": f"Demo search failures for {category}.",
        "predicted_fixes": ["Reduced repeated demo search failures"],
        "fixed": fixed,
        "broke": broke,
        "accepted": accepted,
        "dataset": category,
        "variant": variant,
        "model": model,
        "round": 1,
        "experiment_id": experiment_id,
        "run_id": run_id,
        "status": "accepted" if accepted else "rejected",
    }
    if variant == "sim" and validation_status == "COMPLETE":
        append_sim_memory(memory_record, experiment_id)

    return {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "baseline": baselines,
        "candidate_search_accuracy": candidate_search_accuracy,
        "fixed": fixed,
        "broke": broke,
        "acceptance_diff": diff,
        "accepted": accepted,
        "validation_status": validation_status,
        "validation_coverage": validation_coverage,
        "acceptance_threshold": get_acceptance_threshold(),
        "selected_harness": str(active_harness),
        "interrupted": validation_status != "COMPLETE",
    }


def run_full(delay=1.0, resume_experiment_id=None, dataset_root=None):
    starting = HARNESS_DIR / "harness.txt"
    snapshot_root = str(Path(dataset_root).resolve()) if dataset_root else None
    experiment_id = resume_experiment_id or os.environ.get("RSI_RESUME_EXPERIMENT_ID")
    if experiment_id and not re.fullmatch(r"[a-f0-9]{32}", experiment_id):
        raise ValueError("Resume experiment ID must be a 32-character hexadecimal ID.")
    if experiment_id and not (LOG_DIR / "mmlu_pro_full_runs" / experiment_id / "experiment_state.json").is_file():
        raise FileNotFoundError(f"No resumable full experiment found for ID {experiment_id}.")
    experiment_id = experiment_id or uuid.uuid4().hex
    experiment_dir = LOG_DIR / "mmlu_pro_full_runs" / experiment_id
    state_path = experiment_dir / "experiment_state.json"
    resume = experiment_dir.exists()
    dataset_validation = validate_experiment_datasets(snapshot_root)
    if resume:
        state = read_json(state_path)
        report = state["report"]
        configuration = report["configuration"]
        if configuration.get("dataset_root") != snapshot_root:
            raise RuntimeError("The dataset root differs from the original experiment.")
        for category in CATEGORIES:
            recorded_dataset = configuration["datasets"][category]
            if recorded_dataset.get("manifest_sha256") != dataset_validation[category]["manifest_sha256"]:
                raise RuntimeError(f"{category} dataset manifest changed since this experiment began.")
            for split in SPLITS:
                dataset_file = experiment_dataset_paths(category, snapshot_root)[split]
                if sha256_file(dataset_file) != recorded_dataset[split]["sha256"]:
                    raise RuntimeError(f"{category} {split} dataset changed since this experiment began.")
        if state.get("status") == "complete":
            return report
        current_model = os.environ.get("CLOUDFLARE_MODEL") or model_config.DEFAULT_MODEL
        if configuration.get("provider") != model_config.PROVIDER:
            raise RuntimeError("The provider differs from the original experiment.")
        if configuration.get("model") != current_model:
            raise RuntimeError("The configured model differs from the original experiment.")
        if configuration.get("acceptance_threshold") != get_acceptance_threshold():
            raise RuntimeError("The acceptance threshold differs from the original experiment.")
        starting_digest = report["configuration"]["starting_harness_sha256"]
        if sha256_file(starting) != starting_digest:
            raise RuntimeError("The source harness changed since this experiment began.")
    else:
        starting_text = starting.read_text(encoding="utf-8")
        state = {"status": "running", "baseline_run_ids": {}, "variants": {}}
        report = {
            "mode": "full",
            "experiment_id": experiment_id,
            "configuration": {
                "provider": "cloudflare",
                "model": os.environ.get("CLOUDFLARE_MODEL") or model_config.DEFAULT_MODEL,
                "acceptance_threshold": get_acceptance_threshold(),
                "starting_harness_sha256": sha256_file(starting),
                "dataset_root": snapshot_root,
                "datasets": {},
            },
            "baselines": {},
            "math": {},
            "physics": {},
        }
        for category in CATEGORIES:
            report["configuration"]["datasets"][category] = {
                "source_revision": dataset_validation[category]["source_revision"],
                "revision_pinned": dataset_validation[category]["revision_pinned"],
                "manifest_sha256": dataset_validation[category]["manifest_sha256"],
                **{
                    split: {
                        "count": len(read_jsonl(experiment_dataset_paths(category, snapshot_root)[split])),
                        "sha256": sha256_file(experiment_dataset_paths(category, snapshot_root)[split]),
                    }
                    for split in SPLITS
                },
            }
        state["report"] = report
        write_json(state_path, state)

    baseline_dirs = {}
    for category in CATEGORIES:
        category_dir = experiment_dir / category
        baseline_dir = category_dir / "baseline"
        baseline_harness = baseline_dir / "harness.txt"
        if not baseline_harness.exists():
            baseline_harness.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(starting, baseline_harness)
        baseline_dirs[category] = baseline_dir
        baseline_run_id = state["baseline_run_ids"].setdefault(category, uuid.uuid4().hex)
        write_json(state_path, state)
        if category not in state.get("baseline_complete", []):
            reports = evaluate_splits(
                category,
                baseline_harness,
                baseline_dir,
                variant="baseline",
                delay=delay,
                experiment_id=experiment_id,
                run_id=baseline_run_id,
                snapshot_root=snapshot_root,
            )
            expected_ids = set(range(1, len(read_jsonl(dataset_paths(category)["validation"])) + 1))
            coverage_by_split = {}
            for split in ("search", "validation"):
                rows = read_jsonl(baseline_dir / f"{category}_baseline_{split}.jsonl")
                expected_ids = set(range(
                    1,
                    len(read_jsonl(experiment_dataset_paths(category, snapshot_root)[split])) + 1,
                ))
                coverage_by_split[split] = summarize_validation_coverage(rows, expected_ids)
            baseline_is_complete = all(
                not any(coverage[key] for key in (
                    "missing_predictions", "invalid_predictions", "api_errors",
                    "duplicate_question_ids", "unexpected_question_ids",
                ))
                for coverage in coverage_by_split.values()
            )
            report["baselines"][category] = reports
            if not baseline_is_complete:
                state["status"] = "interrupted"
                state["report"] = report
                state["baseline_coverage"] = {
                    **state.get("baseline_coverage", {}),
                    category: {
                        split: {key: value for key, value in coverage.items() if key != "rows_by_id"}
                        for split, coverage in coverage_by_split.items()
                    },
                }
                write_json(state_path, state)
                return report
            state.setdefault("baseline_complete", []).append(category)
            state["report"] = report
            write_json(state_path, state)

        for variant in ("sim", "no_sim"):
            variant_dir = category_dir / variant
            copied_starting_harness = variant_dir / "starting_harness.txt"
            if not copied_starting_harness.exists():
                copied_starting_harness.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(starting, copied_starting_harness)
            if sha256_file(copied_starting_harness) != report["configuration"]["starting_harness_sha256"]:
                raise RuntimeError("Variant starting harness does not match the frozen source harness.")
            variant_key = f"{category}:{variant}"
            variant_state = state.setdefault("variants", {}).get(variant_key, {})
            variant_report = run_variant(
                category,
                copied_starting_harness,
                variant,
                3,
                variant_dir,
                delay,
                experiment_id=experiment_id,
                baseline_result_dir=baseline_dirs[category],
                run_id=variant_state.get("run_id"),
                resume=resume,
                snapshot_root=snapshot_root,
            )
            state["variants"][variant_key] = {
                "run_id": variant_report["run_id"],
                "complete": not variant_report.get("interrupted", False),
            }
            report[category][variant] = variant_report
            state["report"] = report
            state["status"] = "interrupted" if variant_report.get("interrupted") else "running"
            write_json(state_path, state)
            if variant_report.get("interrupted"):
                return report

    for category in CATEGORIES:
        baseline_harness = baseline_dirs[category] / "harness.txt"
        final_dataset = experiment_dataset_paths(category, snapshot_root)["final_test"]
        for variant in ("sim", "no_sim"):
            variant_report = report[category][variant]
            variant_report["final_test"] = evaluate_final_test_pair(
                category,
                baseline_harness,
                Path(variant_report["selected_harness"]),
                final_dataset,
                experiment_dir / category / variant,
                delay,
                experiment_id,
                variant_report["run_id"],
            )
            if not all(
                result["complete_coverage"]
                for result in variant_report["final_test"].values()
            ):
                state["status"] = "interrupted"
                state["report"] = report
                write_json(state_path, state)
                return report

    report_path = experiment_dir / "experiment_report.json"
    report["report_path"] = str(report_path)
    if report_path.exists():
        report_path = experiment_dir / f"experiment_report_resume_{uuid.uuid4().hex}.json"
        report["report_path"] = str(report_path)
    write_json(report_path, report)
    state["status"] = "complete"
    state["report"] = report
    state["report_path"] = str(report_path)
    write_json(state_path, state)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("demo", "full"))
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--resume-experiment", metavar="EXPERIMENT_ID")
    parser.add_argument("--dataset-root", type=Path)
    args = parser.parse_args()
    if (args.resume_experiment or args.dataset_root) and args.mode != "full":
        parser.error("--resume-experiment and --dataset-root are supported only with full mode.")
    report = (
        run_demo(args.delay)
        if args.mode == "demo"
        else run_full(
            args.delay,
            resume_experiment_id=args.resume_experiment,
            dataset_root=args.dataset_root,
        )
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
