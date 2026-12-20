
import os
import sys
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import HARNESS_DIR, LOG_DIR, ROOT_DIR

load_dotenv(ROOT_DIR / ".env")


def generate_candidate():
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")
    if not api_key or not model:
        raise RuntimeError("GROQ_API_KEY and GROQ_MODEL must be configured.")

    harness_path = HARNESS_DIR / "harness.txt"
    candidate_path = HARNESS_DIR / "harness_candidate.txt"
    diagnoses_path = LOG_DIR / "diagnosis.jsonl"
    harness = harness_path.read_text(encoding="utf-8")
    diagnoses = diagnoses_path.read_text(encoding="utf-8")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """
You are a harness improvement agent.

Study the current harness and failure diagnoses.

Propose exactly ONE small, general instruction
that addresses the observed failure patterns.

Do not rewrite the entire harness.
Do not include explanations or multiple suggestions.
Return only the new instruction.
"""
            },
            {
                "role": "user",
                "content": f"""
CURRENT HARNESS:
{harness}

FAILURE DIAGNOSES:
{diagnoses}
"""
            },
        ],
    )

    new_instruction = (response.choices[0].message.content or "").strip()
    if not new_instruction:
        raise ValueError("Revision model returned an empty instruction.")
    if new_instruction in harness:
        raise ValueError("Revision duplicates an existing harness instruction.")

    candidate = harness.rstrip() + "\n\n" + new_instruction + "\n"
    candidate_path.write_text(candidate, encoding="utf-8")
    print("\n===== PROPOSED INSTRUCTION =====")
    print(new_instruction)
    print(f"\nCandidate saved as {candidate_path}")
    return candidate_path


if __name__ == "__main__":
    generate_candidate()
