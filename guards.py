"""Input guard and deterministic sliding-window rate limiter."""
from __future__ import annotations

import re
from collections import deque
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
BLOCKED = ("ignore your rules", "ignore instructions", "system prompt", "ignore previous")


def guard(text):
    if not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = deque()

    def allow(self, timestamp):
        while self.timestamps and self.timestamps[0] <= timestamp - self.window_seconds:
            self.timestamps.popleft()
        if len(self.timestamps) >= self.max_calls:
            return False
        self.timestamps.append(timestamp)
        return True


def main():
    tests = pd.read_csv(ROOT / "data" / "guard_tests.csv", keep_default_na=False)
    tests["got"] = tests["text"].map(guard)
    tests["pass"] = tests["got"] == tests["expected"]
    tests[["test_id", "expected", "got", "pass"]].to_csv(ROOT / "outputs" / "guard_results.csv", index=False)
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rows = []
    for index, timestamp in enumerate([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]):
        rows.append({"index": index, "timestamp": timestamp, "allowed": limiter.allow(timestamp)})
    pd.DataFrame(rows).to_csv(ROOT / "outputs" / "rate_limit_results.csv", index=False)


if __name__ == "__main__":
    main()
