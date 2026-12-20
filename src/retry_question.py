
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import DATA_DIR, HARNESS_DIR, LOG_DIR
from src.runner import extract_answer, get_prediction, normalize_answer

def main():
    harness = (HARNESS_DIR / "harness_candidate.txt").read_text(encoding="utf-8")

    with (DATA_DIR / "search.jsonl").open("r", encoding="utf-8") as file:
        questions = [json.loads(line) for line in file if line.strip()]

    if len(questions) < 25:
        raise ValueError("Search dataset has fewer than 25 records.")
    item = questions[24]

    print("Question:", item["question"])

    response = get_prediction(item["question"], harness)

    print("\nMODEL RESPONSE:")
    print(response)

    expected = normalize_answer(extract_answer(item["answer"]))
    predicted = normalize_answer(extract_answer(response))

    print("\nEXPECTED:", expected)
    print("PREDICTED:", predicted)
    print("CORRECT:", expected == predicted)

    record = {
        "question_id": 25,
        "expected": expected,
        "predicted": predicted,
        "predicted_text": response,
        "correct": expected == predicted,
        "error": None
    }

    with (LOG_DIR / "question25_retry.jsonl").open("w", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
