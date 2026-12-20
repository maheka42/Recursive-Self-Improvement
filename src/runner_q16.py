
import json
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import EXPERIMENTS_DIR, HARNESS_DIR
from src.runner import extract_answer, get_prediction, normalize_answer


def evaluate_q16(harness_file):
    harness_path = Path(harness_file)
    if not harness_path.is_absolute():
        harness_path = HARNESS_DIR / harness_path
    data_path = EXPERIMENTS_DIR / "q16_test.jsonl"
    output_path = EXPERIMENTS_DIR / (
        "q16_baseline_result.json"
        if harness_path.name == "harness.txt"
        else "q16_candidate_result.json"
    )
    harness = harness_path.read_text(encoding="utf-8")
    raw_data = data_path.read_text(encoding="utf-8")
    parsed_data = json.loads(raw_data)
    data = parsed_data if isinstance(parsed_data, list) else [parsed_data]
    if len(data) != 1:
        raise ValueError(f"Expected exactly one Q16 record, found {len(data)}")
    item = data[0]

    question = item["question"]
    expected = normalize_answer(extract_answer(item["answer"]))

    print(f"\n========== Q16 {harness_path.stem.upper()} TEST ==========")
    print("Expected:", expected)
    print("Question:", question)

    try:
        predicted_text = get_prediction(question, harness)
        predicted = normalize_answer(extract_answer(predicted_text))

        print("\nMODEL RESPONSE:")
        print(predicted_text)

        result = {
            "question": question,
            "expected": expected,
            "predicted": predicted,
            "predicted_text": predicted_text,
            "correct": predicted == expected,
            "error": None,
        }
    except Exception as error:
        result = {
            "question": question,
            "expected": expected,
            "predicted": None,
            "predicted_text": None,
            "correct": False,
            "error": str(error),
        }

    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\nExpected:", expected)
    print("Predicted:", result["predicted"])
    print("Correct:", result["correct"])
    print("Saved:", output_path)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", action="store_true", help="Test harness_candidate.txt")
    args = parser.parse_args()
    filename = "harness_candidate.txt" if args.candidate else "harness.txt"
    evaluate_q16(HARNESS_DIR / filename)


if __name__ == "__main__":
    main()
