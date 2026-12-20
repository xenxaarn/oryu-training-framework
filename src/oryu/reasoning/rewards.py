"""Small deterministic reward helpers for verifiable reasoning experiments.

These functions are intentionally conservative. Exact-match rewards are useful
for tightly specified tasks, but are not a general measure of reasoning quality.
"""

from __future__ import annotations

import math
import re

_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", flags=re.IGNORECASE | re.DOTALL)
_FINAL_PREFIX = re.compile(r"^(?:final\s+)?answer\s*:\s*", flags=re.IGNORECASE)
_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def extract_final_answer(text: str) -> str:
    """Extract an explicit answer tag, an Answer: line, or fall back to full text."""
    tagged = _ANSWER_TAG.findall(text)
    if tagged:
        return tagged[-1].strip()
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    for line in reversed(lines):
        match = _FINAL_PREFIX.match(line)
        if match:
            return line[match.end() :].strip()
    return lines[-1] if lines else ""


def _normalize(value: str) -> str:
    value = value.strip().casefold()
    value = re.sub(r"\s+", " ", value)
    value = value.rstrip(" .,!;:")
    return value


def exact_answer_reward(prediction: str, reference: str, numeric_tolerance: float = 1e-8) -> float:
    """Return 1.0 for matching final answers and 0.0 otherwise.

    Numeric strings are compared with ``math.isclose``. This is a starter reward
    for deterministic tasks only; it should not be used as a universal judge.
    """
    predicted = _normalize(extract_final_answer(prediction))
    expected = _normalize(extract_final_answer(reference))
    if not predicted or not expected:
        return 0.0
    if predicted == expected:
        return 1.0
    if _NUMBER.fullmatch(predicted) and _NUMBER.fullmatch(expected):
        try:
            return float(
                math.isclose(
                    float(predicted), float(expected), rel_tol=numeric_tolerance, abs_tol=numeric_tolerance
                )
            )
        except (OverflowError, ValueError):
            return 0.0
    return 0.0
