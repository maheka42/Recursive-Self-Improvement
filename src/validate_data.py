
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import DATA_DIR

def load_dataset(filename):

    path = Path(filename)
    if not path.is_absolute():
        path = DATA_DIR / path

    if not path.exists():
        raise FileNotFoundError(filename)

    questions = []

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                item = json.loads(line)

            except json.JSONDecodeError as error:
                print("Invalid JSON at line:", line_number)
                raise error

            if "question" not in item or "answer" not in item:
                raise ValueError(
                    f"Missing fields at line {line_number}"
                )

            questions.append(item)

    return questions


def validate():

    search = load_dataset(DATA_DIR / "search.jsonl")
    heldout = load_dataset(DATA_DIR / "heldout.jsonl")

    print("\n===== DATASET VALIDATION =====")

    print("Search questions:", len(search))
    print("Held-out questions:", len(heldout))

    search_set = {
        item["question"].strip().lower()
        for item in search
    }

    heldout_set = {
        item["question"].strip().lower()
        for item in heldout
    }

    overlap = search_set.intersection(heldout_set)

    print("Search duplicates:", len(search) - len(search_set))
    print("Held-out duplicates:", len(heldout) - len(heldout_set))
    print("Overlapping questions:", len(overlap))

    if len(search) == 30 and len(heldout) == 30 and not overlap:
        print("\nSTATUS: DATASET VALID")
    else:
        print("\nSTATUS: DATASET NEEDS CORRECTION")


if __name__ == "__main__":
    validate()
