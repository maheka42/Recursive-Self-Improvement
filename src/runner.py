
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import HARNESS_DIR, LOG_DIR, ROOT_DIR, project_path

load_dotenv(ROOT_DIR / ".env")

MODEL = "openai/gpt-oss-120b"


class IncompleteModelResponseError(RuntimeError):
    def __init__(self, content, finish_reason):
        self.partial_content = content
        self.finish_reason = finish_reason
        super().__init__(f"Model response was incomplete (finish_reason={finish_reason}).")


def extract_answer(text):
    if not text:
        return None

    text = str(text)
    number = r"[-+]?\$?\d[\d,]*(?:\.\d+)?"

    match = re.search(
        rf"####\s*({number})",
        text
    )

    if match:
        return match.group(1).replace("$", "").replace(",", "")

    match = re.search(rf"\\boxed\s*\{{\s*\\?({number})\s*\}}", text)
    if match:
        return match.group(1).replace("$", "").replace(",", "")

    patterns = [
        rf"(?:final answer|answer is|answer:)\s*({number})",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1].replace("$", "").replace(",", "")

    final_line = text.rstrip().splitlines()[-1]
    match = re.fullmatch(rf"\s*(?:####\s*)?({number})\s*[.!]?\s*", final_line)
    if match:
        return match.group(1).replace("$", "").replace(",", "")

    return None


def normalize_answer(value):
    if value is None:
        return None

    try:
        return round(float(str(value).replace("$", "").replace(",", "")), 2)
    except (ValueError, TypeError):
        return None


def get_client(max_retries=2):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set; add it to .env or the environment.")
    return Groq(api_key=api_key, max_retries=max_retries)


def get_prediction(question, harness, max_retries=2):
    response = get_client(max_retries=max_retries).chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": harness},
            {"role": "user", "content": question}
        ],
        temperature=0,
        max_completion_tokens=2048
    )

    if not response.choices:
        raise RuntimeError("Model returned no completion choices.")
    choice = response.choices[0]
    content = choice.message.content
    if choice.finish_reason == "length":
        raise IncompleteModelResponseError(content, choice.finish_reason)
    return content


def evaluate(
    dataset_file,
    run_name,
    harness_file=HARNESS_DIR / "harness.txt",
    output_file=None,
    delay_seconds=1.0,
    stop_on_api_error=False,
    max_retries=None,
):
    dataset_path = project_path(dataset_file)
    harness_path = project_path(harness_file)
    if output_file is None:
        output_path = LOG_DIR / f"{run_name.lower()}_results.jsonl"
    else:
        output_path = project_path(output_file)

    with harness_path.open("r", encoding="utf-8") as f:
        harness = f.read()

    with dataset_path.open("r", encoding="utf-8") as f:
        questions = [
            json.loads(line)
            for line in f if line.strip()
        ]

    results = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]

        expected = extract_answer(item["answer"])
        predicted_text = None
        finish_reason = None
        error = None

        try:
            if max_retries is None:
                predicted_text = get_prediction(question, harness)
            else:
                predicted_text = get_prediction(question, harness, max_retries=max_retries)
        except IncompleteModelResponseError as e:
            predicted_text = e.partial_content
            finish_reason = e.finish_reason
            error = str(e)
        except Exception as e:
            error = str(e)

        predicted = extract_answer(predicted_text) if error is None else None
        expected_number = normalize_answer(expected)
        predicted_number = normalize_answer(predicted)

        correct = (
            expected_number is not None
            and predicted_number is not None
            and expected_number == predicted_number
        )

        record = {
            "run_name": run_name,
            "question_id": index,
            "question": question,
            "expected": expected_number,
            "predicted": predicted_number,
            "predicted_text": predicted_text,
            "finish_reason": finish_reason,
            "correct": correct,
            "error": error
        }

        results.append(record)

        print(
            f"{run_name} | {index}/{len(questions)} | "
            f"Expected: {expected_number} | "
            f"Predicted: {predicted_number} | "
            f"Correct: {correct}"
        )

        if error is not None and stop_on_api_error:
            break
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in results:
            f.write(json.dumps(record) + "\n")

    correct_count = sum(r["correct"] for r in results)
    accuracy = correct_count / len(results) * 100 if results else 0

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Run: {run_name}")
    print(f"Total questions: {len(questions)}")
    print(f"Valid evaluations: {sum(r['error'] is None for r in results)}")
    print(f"Correct: {correct_count}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Saved results: {output_path}")
    print("========================================")

    return accuracy
