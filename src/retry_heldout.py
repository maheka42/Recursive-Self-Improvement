
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import DATA_DIR, HARNESS_DIR, LOG_DIR
from src.runner import extract_answer, get_prediction, normalize_answer

DATASET_FILE = DATA_DIR / "heldout.jsonl"
RESULT_FILE = LOG_DIR / "heldout_candidate_fixed.jsonl"
HARNESS_FILE = HARNESS_DIR / "harness_candidate.txt"


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_jsonl(rows):
    Path(RESULT_FILE).parent.mkdir(parents=True, exist_ok=True)

    with Path(RESULT_FILE).open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    dataset = read_jsonl(DATASET_FILE)
    old_results = read_jsonl(RESULT_FILE)

    with open(HARNESS_FILE, "r", encoding="utf-8") as file:
        harness = file.read()

    # Dataset row number is our question ID.
    results_by_id = {}

    for row in old_results:
        qid = str(row.get("question_id"))

        # Preserve old records using their original question text.
        if qid in ("None", ""):
            for index, item in enumerate(dataset, start=1):
                if row.get("question") == item["question"]:
                    qid = str(index)
                    break

        if qid not in ("None", ""):
            row["question_id"] = int(qid)
            results_by_id[qid] = row

    successful_ids = {
        qid for qid, row in results_by_id.items()
        if row.get("error") is None
        and row.get("predicted") is not None
    }

    print("Existing successful results:", len(successful_ids))
    print("Total held-out questions:", len(dataset))

    for index, item in enumerate(dataset, start=1):
        qid = str(index)

        if qid in successful_ids:
            continue

        print(f"\nRetrying question {index}/{len(dataset)}")

        try:
            predicted_text = get_prediction(
                item["question"],
                harness
            )

            predicted = normalize_answer(
                extract_answer(predicted_text)
            )

            expected = normalize_answer(
                extract_answer(item["answer"])
            )

            if predicted is None or expected is None:
                raise ValueError("Could not extract numerical answer.")

            row = {
                "run_name": "HELDOUT_CANDIDATE",
                "question_id": index,
                "question": item["question"],
                "expected": expected,
                "predicted": predicted,
                "predicted_text": predicted_text,
                "correct": predicted == expected,
                "error": None
            }

            results_by_id[qid] = row
            successful_ids.add(qid)

            save_jsonl(list(results_by_id.values()))

            print(
                f"Expected: {expected} | "
                f"Predicted: {predicted} | "
                f"Correct: {row['correct']}"
            )

            time.sleep(1)

        except Exception as error:
            message = str(error)
            print("Error:", message)

            results_by_id[qid] = {
                "run_name": "HELDOUT_CANDIDATE",
                "question_id": index,
                "question": item["question"],
                "expected": normalize_answer(
                    extract_answer(item["answer"])
                ),
                "predicted": None,
                "predicted_text": None,
                "correct": False,
                "error": message
            }

            save_jsonl(list(results_by_id.values()))

            if "429" in message or "rate_limit" in message.lower():
                print("Rate limit reached. Stopping immediately.")
                break

    final_results = list(results_by_id.values())

    valid = [
        row for row in final_results
        if row.get("error") is None
        and row.get("predicted") is not None
    ]

    correct = sum(row["correct"] for row in valid)

    accuracy = correct / len(valid) * 100 if valid else 0

    print("\n========== HELD-OUT REPORT ==========")
    print("Total questions:", len(dataset))
    print("Successfully evaluated:", len(valid))
    print("Correct answers:", correct)
    print(f"Accuracy on evaluated questions: {accuracy:.2f}%")
    print("Remaining:", len(dataset) - len(valid))
    print("Saved:", RESULT_FILE)


if __name__ == "__main__":
    main()
