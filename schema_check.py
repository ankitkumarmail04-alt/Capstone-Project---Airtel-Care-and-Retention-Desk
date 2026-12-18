"""Validate subscriber rows without normalizing their source values."""
from __future__ import annotations

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def validate_record(record, schema=SCHEMA):
    errors = []
    for field, rules in schema.items():
        value = record.get(field)
        if value is None or (isinstance(value, str) and value.strip() in MISSING):
            if rules.get("required"):
                errors.append((field, "required"))
            continue
        kind = rules["type"]
        if kind == "str":
            parsed = value if isinstance(value, str) else None
        elif kind == "int":
            parsed = safe_int(value)
        elif kind == "float":
            parsed = safe_float(value)
        else:
            parsed = None
        if parsed is None:
            errors.append((field, "type"))
            continue
        if "min" in rules and parsed < rules["min"]:
            errors.append((field, "min"))
        if "max" in rules and parsed > rules["max"]:
            errors.append((field, "max"))
        if "allowed" in rules and parsed not in rules["allowed"]:
            errors.append((field, "allowed"))
    return errors


def main():
    from pathlib import Path

    root = Path(__file__).resolve().parent
    out = root / "outputs"
    out.mkdir(exist_ok=True)
    report = []
    any_violations = {}
    for stage, path in [
        ("raw", root / "data" / "raw_subscribers.csv"),
        ("clean", root / "data" / "clean" / "subscribers.csv"),
    ]:
        if not path.exists():
            continue
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        counts = {}
        rows_bad = 0
        for record in frame.to_dict(orient="records"):
            errors = validate_record(record)
            rows_bad += bool(errors)
            for field, rule in errors:
                counts[(field, rule)] = counts.get((field, rule), 0) + 1
        rule_order = {
            ("contract", "allowed"): 0,
            ("monthly_charges_inr", "min"): 1,
            ("monthly_charges_inr", "required"): 2,
            ("plan_id", "allowed"): 3,
            ("plan_id", "required"): 4,
            ("support_calls_30d", "required"): 5,
            ("tenure_months", "max"): 6,
            ("tenure_months", "min"): 7,
            ("tenure_months", "required"): 8,
        }
        report.extend(
            {"stage": stage, "field": f, "rule": r, "violations": n}
            for (f, r), n in sorted(counts.items(), key=lambda item: rule_order.get(item[0], 99))
        )
        any_violations[stage] = int(rows_bad)
    for stage in ("raw", "clean"):
        report.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation",
                       "violations": any_violations.get(stage, 0)})
    pd.DataFrame(report, columns=["stage", "field", "rule", "violations"]).to_csv(
        out / "validation_report.csv", index=False
    )


if __name__ == "__main__":
    main()
