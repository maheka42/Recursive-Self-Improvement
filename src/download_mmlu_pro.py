"""Download and create reproducible MMLU-Pro Math search/held-out splits.

This writes only to data/mmlu_pro_math/ and never touches the GSM8K files.
Requires the optional Hugging Face datasets package:
    python -m pip install datasets
"""
import hashlib
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import DATA_DIR

DATASET_NAME = "TIGER-Lab/MMLU-Pro"
SOURCE_SPLIT = "test"
CATEGORY = "math"
SEED = 42
SPLIT_SIZE = 100
OUTPUT_DIR = DATA_DIR / "mmlu_pro_math"


def stable_source_id(category, question):
    normalized = " ".join(str(question).split()).casefold()
    digest = hashlib.sha256(f"{category}|{normalized}".encode("utf-8")).hexdigest()
    return f"mmlu-pro:{category}:{digest[:20]}"


def normalize_record(row):
    question = str(row.get("question", "")).strip()
    options = row.get("options")
    answer = str(row.get("answer", "")).strip().upper()
    if not question or not isinstance(options, (list, tuple)) or not 4 <= len(options) <= 10:
        raise ValueError("MMLU-Pro row must contain a question and at least four options.")
    if not all(str(option).strip() for option in options):
        raise ValueError("MMLU-Pro options must be non-empty.")
    if len(answer) != 1 or not ("A" <= answer <= "J"):
        raise ValueError(f"Unsupported MMLU-Pro answer label: {answer!r}")
    answer_index = ord(answer) - ord("A")
    if answer_index >= len(options):
        raise ValueError(f"Answer {answer} has no matching option.")
    category = str(row.get("category", CATEGORY)).strip().lower()
    if category != CATEGORY:
        raise ValueError(f"Expected category {CATEGORY!r}, got {category!r}.")
    return {
        "source_id": stable_source_id(category, question),
        "source": DATASET_NAME,
        "source_split": SOURCE_SPLIT,
        "category": category,
        "task_type": "multiple_choice",
        "question": question,
        "options": [str(option).strip() for option in options],
        "answer": answer,
    }


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def build_splits(rows, seed=SEED, split_size=SPLIT_SIZE):
    math_rows = [normalize_record(row) for row in rows
                 if str(row.get("category", "")).strip().lower() == CATEGORY]
    unique = {}
    for row in math_rows:
        unique.setdefault(row["source_id"], row)
    math_rows = list(unique.values())
    required = split_size * 2
    if len(math_rows) < required:
        raise ValueError(
            f"Need at least {required} unique MMLU-Pro Math questions; found {len(math_rows)}."
        )
    selected = random.Random(seed).sample(math_rows, required)
    search = selected[:split_size]
    heldout = selected[split_size:]
    return search, heldout


def main():
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise SystemExit(
            "Missing optional dependency. Install it with: python -m pip install datasets"
        ) from error

    dataset = load_dataset(DATASET_NAME, split=SOURCE_SPLIT)
    search, heldout = build_splits(dataset)
    write_jsonl(OUTPUT_DIR / "search.jsonl", search)
    write_jsonl(OUTPUT_DIR / "heldout.jsonl", heldout)
    write_jsonl(OUTPUT_DIR / "screening.jsonl", search[:7])

    manifest = {
        "dataset": DATASET_NAME,
        "source_split": SOURCE_SPLIT,
        "category": CATEGORY,
        "seed": SEED,
        "search_count": len(search),
        "heldout_count": len(heldout),
        "screening_count": 7,
        "selection": "deterministic random sample from unique Math-category rows",
        "search_ids": [row["source_id"] for row in search],
        "heldout_ids": [row["source_id"] for row in heldout],
    }
    (OUTPUT_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Created {len(search)} search and {len(heldout)} held-out questions in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
