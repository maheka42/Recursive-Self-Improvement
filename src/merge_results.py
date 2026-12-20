
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import LOG_DIR

old_file = LOG_DIR / "search_candidate_fixed.jsonl"
retry_file = LOG_DIR / "question25_retry.jsonl"
output_file = LOG_DIR / "search_candidate_final.jsonl"

def main():
    with old_file.open(encoding="utf-8") as f:
        old_results = [json.loads(line) for line in f if line.strip()]

    with retry_file.open(encoding="utf-8") as f:
        retry_results = [json.loads(line) for line in f if line.strip()]

# Remove the old missing question 25
    results = [r for r in old_results if r["question_id"] != 25]

# Add the recovered question 25
    results.extend(retry_results)
    results.sort(key=lambda r: r["question_id"])

    if len(results) != 30 or len({r["question_id"] for r in results}) != 30:
        raise ValueError("Merged results must contain 30 unique questions.")
    if not all(r["predicted"] is not None for r in results):
        raise ValueError("Merged results contain missing predictions.")

    correct = sum(r["correct"] for r in results)
    accuracy = correct / 30 * 100

    with output_file.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print("Search candidate evaluation completed")
    print("Total questions:", len(results))
    print("Correct:", correct)
    print(f"Accuracy: {accuracy:.2f}%")
    print("Saved:", output_file)


if __name__ == "__main__":
    main()
