"""Single source of truth for the ticket extraction contract and prompt."""
from __future__ import annotations

import json

CONTRACT = {
    "reasoning": {"type": "string", "description": "one sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"]},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = [
        "Extract the customer message into JSON. Write only valid JSON following this contract:",
        json.dumps(CONTRACT, ensure_ascii=False),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {clean_for_prompt(text)}")
    return "\n".join(lines)


def parse(raw):
    try:
        result = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"parse: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError("parse: expected a JSON object")
    return result


def check(result):
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key {key}")
            continue
        value = result[key]
        allowed_types = rule["type"]
        valid = False
        if "string" in allowed_types if isinstance(allowed_types, list) else allowed_types == "string":
            valid = isinstance(value, str)
        if isinstance(allowed_types, list) and "null" in allowed_types and value is None:
            valid = True
        if allowed_types == "boolean":
            valid = isinstance(value, bool)
        if allowed_types == ["number", "null"]:
            valid = (value is None) or (
                isinstance(value, (int, float)) and not isinstance(value, bool)
            )
        if not valid:
            problems.append(f"wrong type {key}")
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"invalid value {key}")
    return problems
