
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from src import model_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import HARNESS_DIR, LOG_DIR, ROOT_DIR, project_path

load_dotenv(ROOT_DIR / ".env")

MODEL = None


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


def extract_multiple_choice_answer(text, valid_options="ABCDEFGHIJ"):
    """Extract one MMLU-Pro option label without changing GSM8K parsing."""
    if not text:
        return None
    text = str(text).strip()
    patterns = [
        r"####\s*\(?([A-J])\)?",
        r"\\boxed\s*\{\s*([A-J])\s*\}",
        r"(?:final answer|answer is|answer:|correct option is|choose option|option)\s*[:=\-]?\s*\(?([A-J])\)?(?:[\s.,;!]|$)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            answer = matches[-1].upper()
            return answer if answer in valid_options else None

    final_line = text.splitlines()[-1].strip()
    match = re.fullmatch(r"(?:####\s*)?\(?([A-J])\)?[.)]?", final_line, re.IGNORECASE)
    if match:
        answer = match.group(1).upper()
        return answer if answer in valid_options else None
    return None


def normalize_multiple_choice_answer(value, valid_options="ABCDEFGHIJ"):
    if value is None:
        return None
    match = re.fullmatch(r"\s*\(?([A-J])\)?[.)]?\s*", str(value), re.IGNORECASE)
    if not match:
        return None
    answer = match.group(1).upper()
    return answer if answer in valid_options else None


def format_multiple_choice_question(question, options):
    labels = "ABCDEFGHIJ"
    if not isinstance(options, (list, tuple)) or not 1 <= len(options) <= len(labels):
        raise ValueError("Multiple-choice questions must have between 1 and 10 options.")
    rendered = "\n".join(
        f"{labels[index]}. {option}" for index, option in enumerate(options)
    )
    return (
        f"{question}\n\nOptions:\n{rendered}\n\n"
        "Choose the single best option. End your response with exactly one answer "
        "letter (A-J), preferably in the format: Final answer: C."
    )


def normalize_answer(value):
    if value is None:
        return None

    try:
        return round(float(str(value).replace("$", "").replace(",", "")), 2)
    except (ValueError, TypeError):
        return None


def get_client(max_retries=2):
    return model_config.get_client(max_retries=max_retries)


def get_prediction(question, harness, max_retries=2):
    model = model_config.get_model_config()["model"]
    response = get_client(max_retries=max_retries).chat.completions.create(
        model=model,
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
    invalid_output=None,
    api_error_output=None,
    experiment_id=None,
    run_id=None,
):
    dataset_path = project_path(dataset_file)
    harness_path = project_path(harness_file)
    if output_file is None:
        output_path = LOG_DIR / f"{run_name.lower()}_results.jsonl"
    else:
        output_path = project_path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with harness_path.open("r", encoding="utf-8") as f:
        harness = f.read()

    with dataset_path.open("r", encoding="utf-8") as f:
        questions = [
            json.loads(line)
            for line in f if line.strip()
        ]

    results_by_id = {}
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as existing:
            for line in existing:
                if not line.strip():
                    continue
                row = json.loads(line)
                question_id = row.get("question_id")
                if question_id is not None:
                    results_by_id[question_id] = row
    completed_ids = {
        question_id
        for question_id, row in results_by_id.items()
        if row.get("error") is None and row.get("predicted") is not None
    }

    invalid_path = project_path(invalid_output) if invalid_output else LOG_DIR / f"{run_name.lower()}_invalid_responses.jsonl"
    api_error_path = project_path(api_error_output) if api_error_output else LOG_DIR / f"{run_name.lower()}_api_errors.jsonl"
    invalid_path.parent.mkdir(parents=True, exist_ok=True)
    api_error_path.parent.mkdir(parents=True, exist_ok=True)

    for index, item in enumerate(questions, start=1):
        if index in completed_ids:
            continue
        task_type = item.get("task_type", "gsm8k")
        question = item["question"]
        evaluation_question = question
        if task_type == "multiple_choice":
            evaluation_question = format_multiple_choice_question(question, item.get("options"))
            expected = normalize_multiple_choice_answer(item.get("answer"))
        elif task_type == "gsm8k":
            expected = normalize_answer(extract_answer(item["answer"]))
        else:
            raise ValueError(f"Unsupported task_type: {task_type}")

        predicted_text = None
        finish_reason = None
        error = None

        try:
            task_harness = harness
            if task_type == "multiple_choice":
                task_harness = (
                    harness.rstrip()
                    + "\n\nFor multiple-choice questions, select one option and make "
                    "the final answer a single letter from A to J."
                )
            if max_retries is None:
                predicted_text = get_prediction(evaluation_question, task_harness)
            else:
                predicted_text = get_prediction(
                    evaluation_question, task_harness, max_retries=max_retries
                )
        except IncompleteModelResponseError as e:
            predicted_text = e.partial_content
            finish_reason = e.finish_reason
            error = str(e)
            error_type = "incomplete_response"
        except Exception as e:
            error = str(e)
            error_type = "api_error"
        else:
            error_type = None

        if error is None and task_type == "multiple_choice":
            predicted = extract_multiple_choice_answer(predicted_text)
            expected_value = expected
            predicted_value = normalize_multiple_choice_answer(predicted)
        elif error is None:
            predicted = extract_answer(predicted_text)
            expected_value = expected
            predicted_value = normalize_answer(predicted)
        else:
            predicted = None
            expected_value = expected
            predicted_value = None

        if error is None and predicted_value is None:
            error_type = "invalid_response"

        correct = (
            expected_value is not None
            and predicted_value is not None
            and expected_value == predicted_value
        )

        record = {
            "run_name": run_name,
            "experiment_id": experiment_id,
            "run_id": run_id,
            "question_id": index,
            "task_type": task_type,
            "question": question,
            "expected": expected_value,
            "predicted": predicted_value,
            "predicted_text": predicted_text,
            "finish_reason": finish_reason,
            "correct": correct,
            "error": error,
            "error_type": error_type,
        }

        results_by_id[index] = record
        results = [results_by_id[key] for key in sorted(results_by_id)]
        with output_path.open("w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

        print(
            f"{run_name} | {index}/{len(questions)} | "
            f"Expected: {expected_value} | "
            f"Predicted: {predicted_value} | "
            f"Correct: {correct}"
        )

        if error is not None and stop_on_api_error:
            break
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    results = [results_by_id[key] for key in sorted(results_by_id)]
    api_error_count = sum(
        row.get("error_type", "api_error" if row.get("error") else None) == "api_error"
        for row in results
    )
    invalid_count = sum(
        row.get("predicted") is None
        and row.get("error_type", "api_error" if row.get("error") else "invalid_response")
        != "api_error"
        for row in results
    )
    valid_results = [
        r for r in results
        if r["error"] is None and r["predicted"] is not None
    ]
    correct_count = sum(r["correct"] for r in valid_results)
    accuracy = correct_count / len(questions) * 100 if questions else 0
    valid_accuracy = correct_count / len(valid_results) * 100 if valid_results else 0

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Run: {run_name}")
    print(f"Total questions: {len(questions)}")
    print(f"Valid evaluations: {len(valid_results)}")
    print(f"Invalid responses: {invalid_count}")
    print(f"API errors: {api_error_count}")
    print(f"Correct: {correct_count}")
    print(f"Accuracy (all questions): {accuracy:.2f}%")
    print(f"Accuracy (valid responses only): {valid_accuracy:.2f}%")
    print(f"Saved results: {output_path}")
    print("========================================")

    with invalid_path.open("w", encoding="utf-8") as f:
        for result in results:
            if result.get("predicted") is None and result.get("error_type") != "api_error":
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
    with api_error_path.open("w", encoding="utf-8") as f:
        for result in results:
            if result.get("error_type", "api_error" if result.get("error") else None) == "api_error":
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

    return accuracy
