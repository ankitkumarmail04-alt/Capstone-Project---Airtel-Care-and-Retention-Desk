"""Paginated offline ticket ingestion with observable retries."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    rows = []
    stats = {
        "raw_rows_fetched": 0, "api_calls": 0, "pages_with_data": 0,
        "rate_limited_429": 0, "timeouts": 0, "simulated_wait_seconds": 0,
    }
    page = 1
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    while True:
        consecutive_failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                response = api.get(
                    page=page, per_page=per_page,
                    headers={"Authorization": f"Bearer {token}"},
                )
            except requests.exceptions.Timeout:
                consecutive_failures += 1
                stats["timeouts"] += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"five consecutive failures on page {page}")
                wait = 2 ** (consecutive_failures - 1)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue
            status = response.status_code
            if status in (400, 401):
                raise RuntimeError(f"ticket API returned HTTP {status}")
            if status == 429:
                consecutive_failures += 1
                stats["rate_limited_429"] += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"five consecutive failures on page {page}")
                wait = int(response.headers.get("Retry-After")) if "Retry-After" in response.headers else 2 ** (consecutive_failures - 1)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue
            if status != 200:
                raise RuntimeError(f"ticket API returned HTTP {status}")
            batch = response.json()
            if not batch:
                stats["raw_rows_fetched"] = len(rows)
                return rows, stats
            rows.extend(batch)
            stats["pages_with_data"] += 1
            page += 1
            break


def main():
    root = Path(__file__).resolve().parent
    (root / "outputs").mkdir(exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda seconds: None)
    seen = set()
    unique = []
    for row in rows:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique.append(row)
    api = MockTicketAPI()
    response = api.get(page=1, per_page=50)
    stats.update({
        "unique_tickets": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "auth_failure_status": response.status_code,
        "auth_failure_retried": False,
    })
    (root / "outputs" / "ingest_report.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
