
import os
import json
import sys

from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import LOG_DIR, ROOT_DIR

load_dotenv(ROOT_DIR / ".env")


def get_client_and_model():
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")
    if not api_key or not model:
        raise RuntimeError("GROQ_API_KEY and GROQ_MODEL must be configured.")
    return Groq(api_key=api_key), model


# ----------------------------------
# 2. LOAD SEARCH FAILURES
# ----------------------------------

def load_failures():

    failures = []

    with open(
        LOG_DIR / "failures.jsonl",
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            item = json.loads(line)

            if "search" in item["dataset"] or "screening" in item["dataset"]:
                failures.append(item)

    return failures


# ----------------------------------
# 3. BUILD DIAGNOSIS PROMPT
# ----------------------------------

def build_prompt(failure):

    return f"""
You are an AI mathematical failure analyst.

Analyze the following failed GSM8K solution.

QUESTION:
{failure["question"]}

EXPECTED ANSWER:
{failure["expected"]}

MODEL PREDICTION:
{failure["predicted"]}

MODEL RESPONSE:
{failure["response"][:12000]}

Identify the most likely reason for the failure.

Choose exactly one category:
- arithmetic_error
- reasoning_error
- question_interpretation
- incomplete_solution
- answer_extraction
- other
- uncertain

Return ONLY valid JSON in this format:

{{
  "category": "reasoning_error",
  "explanation": "Brief explanation based on the evidence.",
  "evidence": "Specific part of the response supporting the diagnosis.",
  "suggested_instruction": "One possible instruction to investigate."
}}

Do not invent evidence.
If the cause cannot be established, use uncertain.
"""


# ----------------------------------
# 4. CALL DIAGNOSIS AI
# ----------------------------------

def diagnose(failure):

    prompt = build_prompt(failure)
    client, model = get_client_and_model()

    response = client.chat.completions.create(

        model=model,

        temperature=0,

        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful mathematical "
                    "error-analysis assistant. "
                    "Never invent evidence."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    result = response.choices[0].message.content

    try:
        diagnosis = json.loads(result)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("Diagnosis response was not valid JSON.") from error
    required = {"category", "explanation", "evidence", "suggested_instruction"}
    if not isinstance(diagnosis, dict) or not required.issubset(diagnosis):
        raise ValueError("Diagnosis response is missing required fields.")
    return diagnosis


# ----------------------------------
# 5. RUN FAILURE DIAGNOSIS
# ----------------------------------

def main():

    failures = load_failures()

    output_path = LOG_DIR / "diagnosis.jsonl"

    print("\n===== AI FAILURE DIAGNOSIS =====")

    print("Search failures to analyze:", len(failures))

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as output:

        for index, failure in enumerate(failures, 1):

            print(
                f"\nAnalyzing failure {index}/{len(failures)}"
            )

            try:

                diagnosis = diagnose(failure)

                record = {
                    "question_id": failure["question_id"],
                    "category": diagnosis["category"],
                    "explanation": diagnosis["explanation"],
                    "evidence": diagnosis["evidence"],
                    "suggested_instruction": diagnosis[
                        "suggested_instruction"
                    ]
                }

                output.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

                output.flush()

                print("Category:", record["category"])
                print("Explanation:", record["explanation"])

            except Exception as error:

                print("Diagnosis failed:", error)

    print("\nDiagnosis report saved:", output_path)


if __name__ == "__main__":
    main()
