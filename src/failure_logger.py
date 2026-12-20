
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import LOG_DIR

INPUT_FILES = [
    "search_baseline.jsonl",
    "heldout_baseline.jsonl"
]


def load_records(filename):

    path = Path(filename)
    if not path.is_absolute():
        path = LOG_DIR / path

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    records = []

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                records.append(json.loads(line))

    return records


def analyze_failures(input_files=None):

    failures = []
    input_files = input_files or INPUT_FILES

    for filename in input_files:

        records = load_records(filename)
        dataset_name = Path(filename).stem

        print("\nDataset:", dataset_name)
        print("Recorded questions:", len(records))

        for record in records:

            if not record["correct"]:

                failures.append({

                    "dataset": dataset_name,

                    "question_id": record["question_id"],

                    "question": record["question"],

                    "expected": record["expected"],

                    "predicted": record["predicted"],

                    "response": record.get("predicted_text") or "",

                    "error": record.get("error")
                })

    output = LOG_DIR / "failures.jsonl"

    with open(output, "w", encoding="utf-8") as file:

        for failure in failures:

            file.write(
                json.dumps(failure, ensure_ascii=False) + "\n"
            )

    print("\n===== FAILURE ANALYSIS SUMMARY =====")
    print("Total failures:", len(failures))
    print("Saved:", output)

    for failure in failures:

        print(
            failure["dataset"],
            "| Question:", failure["question_id"],
            "| Expected:", failure["expected"],
            "| Predicted:", failure["predicted"]
        )

    return failures


if __name__ == "__main__":
    analyze_failures()
