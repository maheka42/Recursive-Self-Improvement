"""Build auditable clean dataset subsets without editing source data."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import DATA_DIR, LOG_DIR


def read_jsonl(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def normalize_question(question):
    return " ".join(question.split()).casefold()


def build_clean_datasets(data_dir=DATA_DIR, manifest_path=None):
    data_dir = Path(data_dir)
    manifest_path = Path(manifest_path or data_dir / "clean_exclusions.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    exclusions = {}
    for exclusion in manifest.get("exclusions", []):
        dataset = exclusion["dataset"]
        question_id = exclusion["question_id"]
        if dataset not in {"search", "heldout"} or not exclusion.get("reason", "").strip():
            raise ValueError(f"Invalid exclusion record: {exclusion}")
        key = (dataset, question_id)
        if key in exclusions:
            raise ValueError(f"Duplicate exclusion record: {key}")
        exclusions[key] = exclusion["reason"]

    clean = {}
    for dataset in ("search", "heldout"):
        source = read_jsonl(data_dir / f"{dataset}.jsonl")
        excluded_ids = {
            question_id for name, question_id in exclusions if name == dataset
        }
        if any(question_id < 1 or question_id > len(source) for question_id in excluded_ids):
            raise ValueError(f"Exclusion ID outside {dataset} source dataset")
        clean[dataset] = [
            row for question_id, row in enumerate(source, start=1)
            if question_id not in excluded_ids
        ]
        write_jsonl(data_dir / f"{dataset}_clean.jsonl", clean[dataset])

    search_questions = {normalize_question(row["question"]) for row in clean["search"]}
    heldout_questions = {normalize_question(row["question"]) for row in clean["heldout"]}
    overlap = search_questions & heldout_questions
    if overlap:
        raise ValueError(f"Clean search and held-out datasets overlap: {len(overlap)} questions")
    if len(clean["search"]) < 7:
        raise ValueError("Clean search dataset must contain at least seven screening questions")

    screening = clean["search"][:7]
    write_jsonl(data_dir / "search_clean_screening.jsonl", screening)
    return {
        "search_original": len(read_jsonl(data_dir / "search.jsonl")),
        "search_included": len(clean["search"]),
        "heldout_original": len(read_jsonl(data_dir / "heldout.jsonl")),
        "heldout_included": len(clean["heldout"]),
        "search_excluded": sum(name == "search" for name, _ in exclusions),
        "heldout_excluded": sum(name == "heldout" for name, _ in exclusions),
        "screening_questions": len(screening),
        "overlap": len(overlap),
    }


def replay_clean_baseline(clean_dataset_file, original_baseline_file, output_file):
    clean_rows = read_jsonl(clean_dataset_file)
    recorded_rows = read_jsonl(original_baseline_file)
    by_question = {
        normalize_question(row["question"]): row
        for row in recorded_rows
    }
    if len(by_question) != len(recorded_rows):
        raise ValueError(f"Duplicate question text in baseline {original_baseline_file}")

    replay = []
    for question_id, item in enumerate(clean_rows, start=1):
        key = normalize_question(item["question"])
        if key not in by_question:
            raise ValueError(f"Missing saved baseline result for: {item['question']}")
        source = by_question[key]
        replay.append({
            **source,
            "run_name": "CLEAN_ACTIVE_BASELINE_REPLAY",
            "question_id": question_id,
            "question": item["question"],
            "predicted_text": source.get("predicted_text"),
            "error": source.get("error"),
            "source_question_id": source.get("question_id"),
        })
    write_jsonl(output_file, replay)
    return replay


if __name__ == "__main__":
    print(json.dumps(build_clean_datasets(), indent=2))