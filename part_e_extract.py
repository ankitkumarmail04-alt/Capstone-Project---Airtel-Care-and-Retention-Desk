"""Validate offline ticket extraction, measure retries and prompt cleaning."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

ROOT = Path(__file__).resolve().parent


def extract(ticket_id, text, max_attempts):
    failure = ""
    for attempt in range(1, max_attempts + 1):
        feedback = f"Your previous response was invalid: {failure}" if failure else ""
        prompt = build_prompt(text, feedback)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            failure = str(exc)
            reason = "parse"
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "",
                        "issue_type": result["issue_type"], "urgency": result["urgency"],
                        "calls": attempt, "prompt_chars": 0}
            failure = "; ".join(problems)
            reason = "validation"
        if attempt == max_attempts:
            return {"status": "rejected", "attempts": attempt, "failure_reason": reason,
                    "issue_type": "", "urgency": "", "calls": attempt, "prompt_chars": 0}
    raise RuntimeError("unreachable extraction state")


def run_sample(sample, max_attempts):
    results = []
    prompt_chars = 0
    for row in sample.itertuples(index=False):
        feedback = ""
        for attempt in range(1, max_attempts + 1):
            prompt = build_prompt(row.text, feedback)
            prompt_chars += len(prompt)
            raw = mock_extract(prompt, row.ticket_id, attempt)
            try:
                parsed = parse(raw)
            except ValueError as exc:
                feedback = f"Your previous response was invalid: parse failure ({exc})"
                if attempt == max_attempts:
                    results.append({"ticket_id": row.ticket_id, "status": "rejected", "attempts": attempt,
                                    "failure_reason": "parse", "issue_type": "", "urgency": ""})
                continue
            problems = check(parsed)
            if not problems:
                results.append({"ticket_id": row.ticket_id, "status": "accepted", "attempts": attempt,
                                "failure_reason": "", "issue_type": parsed["issue_type"],
                                "urgency": parsed["urgency"]})
                break
            feedback = "Your previous response was invalid: " + "; ".join(problems)
            if attempt == max_attempts:
                results.append({"ticket_id": row.ticket_id, "status": "rejected", "attempts": attempt,
                                "failure_reason": "validation", "issue_type": "", "urgency": ""})
    return results, prompt_chars


def main():
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv", keep_default_na=False)
    sample = tickets.sort_values("ticket_id", kind="stable").head(300).copy()
    before = sum(len(text) for text in sample["text"])
    after = sum(len(clean_for_prompt(text)) for text in sample["text"])
    (out / "prompt_cleaning.json").write_text(json.dumps({
        "chars_before": before, "chars_after": after,
        "reduction_pct": (before - after) / before * 100,
    }, indent=2), encoding="utf-8")

    tradeoff = []
    two_attempt_results = None
    for attempts in (1, 2, 3):
        results, prompt_chars = run_sample(sample, attempts)
        accepted = sum(row["status"] == "accepted" for row in results)
        tradeoff.append({
            "max_attempts": attempts, "accepted": accepted,
            "rejected": len(results) - accepted,
            "mean_attempts": sum(row["attempts"] for row in results) / len(sample),
            "prompt_chars": prompt_chars,
        })
        if attempts == 2:
            two_attempt_results = results
    pd.DataFrame(tradeoff).to_csv(out / "extraction_tradeoff.csv", index=False)
    results_frame = pd.DataFrame(two_attempt_results)
    results_frame.to_csv(out / "extraction_results.csv", index=False)
    categories = sample.set_index("ticket_id")["category"]
    expected = {"billing": "billing", "router": "technical", "roaming": "technical",
                "sim": "technical", "cancellation": "cancellation", "other": "other"}
    accepted = results_frame.loc[results_frame.status == "accepted"]
    agreement = sum(
        row.issue_type == expected[categories[row.ticket_id]]
        for row in accepted.itertuples(index=False)
    ) / len(accepted)
    (out / "extraction_quality.json").write_text(json.dumps({
        "accepted": len(accepted), "issue_type_agreement": agreement,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
