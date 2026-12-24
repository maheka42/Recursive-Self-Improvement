"""Validate the isolated MMLU-Pro Math splits."""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.download_mmlu_pro import OUTPUT_DIR, SPLIT_SIZE


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate(search_file=None, heldout_file=None, expected_count=SPLIT_SIZE):
    search_path = Path(search_file) if search_file else OUTPUT_DIR / "search.jsonl"
    heldout_path = Path(heldout_file) if heldout_file else OUTPUT_DIR / "heldout.jsonl"
    search = read_jsonl(search_path)
    heldout = read_jsonl(heldout_path)

    for label, rows in (("search", search), ("heldout", heldout)):
        if len(rows) != expected_count:
            raise ValueError(f"{label} must contain {expected_count} rows; found {len(rows)}.")
        ids = [row.get("source_id") for row in rows]
        if any(not value for value in ids) or len(ids) != len(set(ids)):
            raise ValueError(f"{label} contains missing or duplicate source IDs.")
        for index, row in enumerate(rows, start=1):
            if row.get("task_type") != "multiple_choice":
                raise ValueError(f"{label} row {index} has an unsupported task_type.")
            if row.get("category") != "math":
                raise ValueError(f"{label} row {index} is not in the Math category.")
            options = row.get("options")
            answer = row.get("answer")
            if not isinstance(options, list) or not 4 <= len(options) <= 10:
                raise ValueError(f"{label} row {index} has invalid options.")
            if not isinstance(answer, str) or len(answer) != 1 or answer not in "ABCDEFGHIJ":
                raise ValueError(f"{label} row {index} has an invalid answer label.")
            if ord(answer) - ord("A") >= len(options):
                raise ValueError(f"{label} row {index} answer is outside its options.")

    search_ids = {row["source_id"] for row in search}
    heldout_ids = {row["source_id"] for row in heldout}
    overlap = search_ids & heldout_ids
    if overlap:
        raise ValueError(f"Search and held-out overlap: {len(overlap)} source IDs.")

    return {
        "search_count": len(search),
        "heldout_count": len(heldout),
        "overlap_count": len(overlap),
        "valid": True,
    }


def validate_category(category, root=None, expected_count=100):
    category = category.strip().lower()
    root = Path(root) if root else OUTPUT_DIR.parent / f"mmlu_pro_{category}"
    split_names = ("search", "validation", "final_test")
    rows_by_split = {
        name: read_jsonl(root / f"{name}.jsonl")
        for name in split_names
    }
    ids_by_split = {}
    for name, rows in rows_by_split.items():
        if len(rows) != expected_count:
            raise ValueError(f"{category} {name} must contain {expected_count} rows; found {len(rows)}.")
        ids = [row.get("source_id") for row in rows]
        if any(not value for value in ids) or len(ids) != len(set(ids)):
            raise ValueError(f"{category} {name} contains missing or duplicate source IDs.")
        for index, row in enumerate(rows, start=1):
            if row.get("task_type") != "multiple_choice":
                raise ValueError(f"{category} {name} row {index} is unsupported.")
            if row.get("category") != category:
                raise ValueError(f"{category} {name} row {index} is wrong category.")
            options = row.get("options")
            answer = row.get("answer")
            if not isinstance(options, list) or not 4 <= len(options) <= 10:
                raise ValueError(f"{category} {name} row {index} has invalid options.")
            if not isinstance(answer, str) or len(answer) != 1 or answer not in "ABCDEFGHIJ":
                raise ValueError(f"{category} {name} row {index} has invalid answer.")
            if ord(answer) - ord("A") >= len(options):
                raise ValueError(f"{category} {name} row {index} answer is outside options.")
        ids_by_split[name] = set(ids)

    overlap = set()
    overlap |= ids_by_split["search"] & ids_by_split["validation"]
    overlap |= ids_by_split["search"] & ids_by_split["final_test"]
    overlap |= ids_by_split["validation"] & ids_by_split["final_test"]
    if overlap:
        raise ValueError(f"{category} splits overlap: {len(overlap)} source IDs.")

    return {
        "category": category,
        "search_count": len(rows_by_split["search"]),
        "validation_count": len(rows_by_split["validation"]),
        "final_test_count": len(rows_by_split["final_test"]),
        "overlap_count": len(overlap),
        "valid": True,
    }


def main():
    print(json.dumps({
        "math": validate_category("math"),
        "physics": validate_category("physics"),
    }, indent=2))


if __name__ == "__main__":
    main()
