"""Configuration shared by experiment controllers."""

import os


DEFAULT_ACCEPTANCE_THRESHOLD = 6
ACCEPTANCE_THRESHOLD_ENV = "RSI_ACCEPTANCE_THRESHOLD"


def get_acceptance_threshold(environ=None):
    environ = os.environ if environ is None else environ
    raw_value = environ.get(ACCEPTANCE_THRESHOLD_ENV)
    if raw_value is None or not str(raw_value).strip():
        return DEFAULT_ACCEPTANCE_THRESHOLD
    try:
        threshold = int(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{ACCEPTANCE_THRESHOLD_ENV} must be a non-negative integer.") from error
    if threshold < 0:
        raise ValueError(f"{ACCEPTANCE_THRESHOLD_ENV} must be a non-negative integer.")
    return threshold