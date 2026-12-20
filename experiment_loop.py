
import json
import shutil
import subprocess
import sys
from pathlib import Path

from runner import evaluate


# =====================================================
# CONFIGURATION
# =====================================================

TOTAL_ROUNDS = 3
MIN_SCREENING_CORRECT = 7  # Candidate must score 7 out of 7
SCREENING_FILE = "search_7.jsonl"

BASELINE_SEARCH_FILE = "logs/search_baseline.jsonl"
BASELINE_HELDOUT_FILE = "logs/heldout_baseline.jsonl"

HARNESS_FILE = Path("harness.txt")
CANDIDATE_FILE = Path("harness_candidate.txt")

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)


# =====================================================
# JSONL UTILITIES
# =====================================================

def read_jsonl(filename):

    path = Path(filename)

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {filename}")

    records = []

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue