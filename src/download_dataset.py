
import json
import random
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import DATA_DIR

URLS = {
    "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
}


def download(url):

    print("Downloading GSM8K...")

    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read().decode("utf-8")

    return [json.loads(line) for line in data.splitlines() if line.strip()]


def save(filename, data):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / filename
    with path.open("w", encoding="utf-8") as file:
        for item in data:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("Saved:", path)


def main():
    train = download(URLS["train"])
    test = download(URLS["test"])

    print("Train examples:", len(train))
    print("Test examples:", len(test))

    rng = random.Random(42)
    save("search.jsonl", rng.sample(train, 30))
    save("heldout.jsonl", rng.sample(test, 30))
    print("\nGSM8K DATASET READY")


if __name__ == "__main__":
    main()
