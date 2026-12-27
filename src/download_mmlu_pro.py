"""Download and create reproducible MMLU-Pro Math and Physics splits.

This writes only to a newly reserved snapshot directory and never touches
historical GSM8K or earlier MMLU-Pro snapshots. Requires Hugging Face datasets.
"""
import hashlib
import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import DATA_DIR
from src.dataset_snapshots import reserve_snapshot_dir

DATASET_NAME = "TIGER-Lab/MMLU-Pro"
SOURCE_SPLIT = "test"
CATEGORY = "math"
CATEGORIES = ("math", "physics")
SEED = 42
SPLIT_SIZE = 100
OUTPUT_DIR = DATA_DIR / "mmlu_pro_math"


def stable_source_id(category, question):
    normalized = " ".join(str(question).split()).casefold()
    digest = hashlib.sha256(f"{category}|{normalized}".encode("utf-8")).hexdigest()
    return f"mmlu-pro:{category}:{digest[:20]}"


def normalize_record(row, category=CATEGORY):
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
    category = str(row.get("category", category)).strip().lower()
    if category not in CATEGORIES:
        raise ValueError(f"Unsupported MMLU-Pro category: {category!r}.")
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
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_dataset_revision(revision=None, api=None):
    """Resolve a branch/tag/default to an immutable Hugging Face commit SHA."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    info = api.dataset_info(DATASET_NAME, revision=revision)
    resolved = getattr(info, "sha", None)
    if not isinstance(resolved, str) or not resolved.strip():
        raise RuntimeError("Hugging Face did not return an immutable dataset revision SHA.")
    return resolved.strip()


def build_splits(rows, seed=SEED, split_size=SPLIT_SIZE):
    math_rows = []
    skipped = []

    for row in rows:
        if str(row.get("category", "")).strip().lower() != CATEGORY:
            continue

        options = row.get("options")
        if not isinstance(options, (list, tuple)) or not 4 <= len(options) <= 10:
            skipped.append(row.get("question_id"))
            continue

        math_rows.append(normalize_record(row))

    if skipped:
        print(
            f"WARNING: Skipped {len(skipped)} invalid Math question(s): {skipped}",
            file=sys.stderr,
        )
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


def build_category_splits(rows, category, seed=SEED, split_size=SPLIT_SIZE):
    """Build search, validation, and final-test splits with no overlap."""
    category = category.strip().lower()
    unique = {}
    skipped = 0
    for row in rows:
        if str(row.get("category", "")).strip().lower() != category:
            continue
        try:
            normalized = normalize_record_for_category(row, category)
        except ValueError:
            skipped += 1
            continue
        unique.setdefault(normalized["source_id"], normalized)

    rows = list(unique.values())
    required = split_size * 3
    if len(rows) < required:
        raise ValueError(
            f"Need at least {required} unique MMLU-Pro {category.title()} questions; "
            f"found {len(rows)} (skipped {skipped})."
        )
    selected = random.Random(seed).sample(rows, required)
    return (
        selected[:split_size],
        selected[split_size:split_size * 2],
        selected[split_size * 2:],
    )


def normalize_record_for_category(row, category):
    """Normalize a record without forcing the module-level Math category."""
    normalized = normalize_record(row, category)
    normalized["category"] = category
    normalized["source_id"] = stable_source_id(category, normalized["question"])
    return normalized


def main():
    parser = argparse.ArgumentParser(description="Create immutable MMLU-Pro splits.")
    parser.add_argument("--output-dir", help="New, non-existing directory for this snapshot.")
    parser.add_argument(
        "--revision",
        help="Optional Hugging Face branch, tag, or commit to resolve and pin for this snapshot.",
    )
    args = parser.parse_args()
    revision = resolve_dataset_revision(args.revision)
    snapshot_root = reserve_snapshot_dir(
        DATA_DIR / "snapshots", "mmlu_pro", args.output_dir
    )
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise SystemExit(
            "Missing optional dependency. Install it with: python -m pip install datasets"
        ) from error

    dataset = load_dataset(DATASET_NAME, split=SOURCE_SPLIT, revision=revision)

    math_search, heldout_math = build_splits(dataset)
    legacy_math_dir = snapshot_root / "legacy_mmlu_pro_math"
    write_jsonl(legacy_math_dir / "search.jsonl", math_search)
    write_jsonl(legacy_math_dir / "heldout.jsonl", heldout_math)
    write_jsonl(legacy_math_dir / "screening.jsonl", math_search[:7])

    for category in CATEGORIES:
        search, validation, final_test = build_category_splits(
            dataset, category, seed=SEED, split_size=SPLIT_SIZE
        )
        output_dir = snapshot_root / f"mmlu_pro_{category}"
        write_jsonl(output_dir / "search.jsonl", search)
        write_jsonl(output_dir / "validation.jsonl", validation)
        write_jsonl(output_dir / "final_test.jsonl", final_test)
        write_jsonl(output_dir / "screening.jsonl", search[:7])
        manifest = {
            "dataset": DATASET_NAME,
            "source_split": SOURCE_SPLIT,
            "source_revision": revision,
            "revision_pinned": True,
            "category": category,
            "seed": SEED,
            "search_count": len(search),
            "validation_count": len(validation),
            "final_test_count": len(final_test),
            "screening_count": 7,
            "selection": f"deterministic random sample from unique {category.title()}-category rows",
            "sha256": {
                split: sha256_file(output_dir / f"{split}.jsonl")
                for split in ("search", "validation", "final_test")
            },
            "search_ids": [row["source_id"] for row in search],
            "validation_ids": [row["source_id"] for row in validation],
            "final_test_ids": [row["source_id"] for row in final_test],
        }
        (output_dir / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        print(
            f"Created {len(search)} search, {len(validation)} validation, and "
            f"{len(final_test)} final-test {category.title()} questions in {output_dir}"
        )


if __name__ == "__main__":
    main()
