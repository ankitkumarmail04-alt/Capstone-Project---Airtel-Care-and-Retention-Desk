"""Audit, validate and reproducibly clean the generated source tables."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import main as validate_all

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MISSING = {"", "NA", "null", "None"}
OUTPUT_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
    "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
    "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed",
    "billing_mismatch", "signup_date_invalid",
]


def _missing(series):
    return series.astype(str).str.strip().isin(MISSING)


def audit_subscribers(raw, plans):
    values = raw.copy()
    def numeric(col):
        return pd.to_numeric(values[col].replace(list(MISSING), np.nan), errors="coerce")

    tenure = numeric("tenure_months")
    charges = numeric("monthly_charges_inr")
    billed = numeric("total_billed_inr")
    valid_tenure = tenure.between(1, 72)
    valid_charges = charges > 0
    valid_bill_inputs = valid_tenure & valid_charges
    mismatch = valid_bill_inputs & ((billed - tenure * charges).abs() > 0.01)
    plan_ids = set(plans["plan_id"].astype(str))
    plan_values = values["plan_id"].astype(str).str.strip()
    checks = [
        ("rows", len(values)),
        ("exact_duplicate_rows", int(values.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(values.drop_duplicates().duplicated("subscriber_id").sum())),
        ("missing_tenure_months", int(_missing(values["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(_missing(values["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(_missing(values["support_calls_30d"]).sum())),
        ("missing_plan_id", int(_missing(values["plan_id"]).sum())),
        ("contract_distinct_raw", int(values["contract"].nunique(dropna=False))),
        ("city_distinct_raw", int(values["city"].nunique(dropna=False))),
        ("tenure_out_of_range", int((tenure.notna() & ~valid_tenure).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & ~valid_charges).sum())),
        ("billing_total_mismatch", int(mismatch.sum())),
        ("unparseable_signup_date", int(pd.to_datetime(values["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int((~_missing(values["plan_id"]) & ~plan_values.isin(plan_ids)).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def clean_subscribers(raw, plans):
    frame = raw.copy()
    for column in frame.columns:
        frame[column] = frame[column].astype(str).map(lambda value: " ".join(value.split()))
        if column != "cancellation_reason":
            frame.loc[frame[column].isin(MISSING), column] = np.nan
    frame["name"] = frame["name"].str.title()
    frame["phone"] = frame["phone"].fillna("").str.replace(r"\D", "", regex=True).str[-10:]
    frame["contract"] = frame["contract"].str.lower().str.replace(" ", "-", regex=False)
    frame["contract"] = frame["contract"].replace({"mnth-to-month": "month-to-month"})
    frame["city"] = frame["city"].str.title()
    before_exact = len(frame)
    frame = frame.drop_duplicates(keep="first")
    exact_dropped = before_exact - len(frame)

    frame["_file_order"] = np.arange(len(frame))
    frame["_sort_date"] = pd.to_datetime(frame["last_updated"], errors="coerce")
    before_key_dedup = len(frame)
    frame = frame.sort_values(["_sort_date", "_file_order"], kind="stable")
    frame = frame.drop_duplicates("subscriber_id", keep="last")
    stale_dropped = before_key_dedup - len(frame)
    frame = frame.drop(columns=["_file_order", "_sort_date"])

    valid_plans = set(plans["plan_id"].astype(str))
    missing_plan = frame["plan_id"].isna()
    unknown_plan = frame["plan_id"].notna() & ~frame["plan_id"].isin(valid_plans)
    rejects = []
    for mask, reason in [(missing_plan, "missing_plan_id"), (unknown_plan, "unknown_plan_id")]:
        for row in frame.loc[mask].itertuples(index=False):
            rejects.append({"entity": "subscriber", "record_id": row.subscriber_id, "reason": reason})
    frame = frame.loc[~(missing_plan | unknown_plan)].copy()

    for column in ["tenure_months", "monthly_charges_inr", "support_calls_30d",
                   "retention_offer_declined", "churned", "total_billed_inr"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.loc[~frame["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    frame.loc[frame["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    for column in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        frame[f"{column}_imputed"] = frame[column].isna()
    frame["tenure_months"] = frame["tenure_months"].fillna(frame["tenure_months"].median())
    frame["support_calls_30d"] = frame["support_calls_30d"].fillna(frame["support_calls_30d"].median())
    plan_medians = frame.groupby("plan_id")["monthly_charges_inr"].transform("median")
    frame["monthly_charges_inr"] = frame["monthly_charges_inr"].fillna(plan_medians)

    parsed = pd.to_datetime(frame["signup_date"], errors="coerce")
    frame["signup_date_invalid"] = parsed.isna()
    frame["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    frame["billing_mismatch"] = (
        (frame["total_billed_inr"] - frame["tenure_months"] * frame["monthly_charges_inr"]).abs() > 0.01
    ) & ~frame["tenure_months_imputed"] & ~frame["monthly_charges_inr_imputed"]
    for column in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        frame[column] = frame[column].fillna(0).astype(int)
    frame = frame.sort_values("subscriber_id", kind="stable").reset_index(drop=True)
    return frame[OUTPUT_COLUMNS], rejects, exact_dropped, stale_dropped


def clean_other_sources(subscribers):
    valid_ids = set(subscribers["subscriber_id"])
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda seconds: None)
    ticket_by_id = {}
    for row in rows:
        ticket_by_id.setdefault(row["ticket_id"], row)
    tickets = list(ticket_by_id.values())
    rejected = []
    kept_tickets = []
    for row in tickets:
        if row["subscriber_id"] not in valid_ids:
            rejected.append({"entity": "ticket", "record_id": row["ticket_id"], "reason": "orphan_subscriber"})
        else:
            item = dict(row)
            item["created_at"] = pd.to_datetime(item["created_at"], errors="coerce").isoformat()
            if item["resolution_hours"] is None:
                item["resolution_hours"] = ""
            kept_tickets.append(item)
    ticket_columns = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
                      "city", "agent_id", "resolution_hours", "text"]
    tickets_frame = pd.DataFrame(kept_tickets, columns=ticket_columns).sort_values("ticket_id")

    usage = pd.read_csv(DATA / "monthly_usage.csv", dtype={"subscriber_id": str}, keep_default_na=False)
    kept_usage = usage.loc[usage["subscriber_id"].isin(valid_ids)].copy()
    orphans = usage.loc[~usage["subscriber_id"].isin(valid_ids)]
    for row in orphans.itertuples(index=False):
        rejected.append({"entity": "monthly_usage", "record_id": f"{row.subscriber_id}|{row.month}",
                         "reason": "orphan_subscriber"})
    return tickets_frame, kept_usage, rejected


def imputation_experiment(clean):
    eligible = clean.loc[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").copy()
    values = eligible["monthly_charges_inr"].astype(float).to_numpy()
    rng = random.Random(7)
    hidden_indices = set(rng.sample(range(len(eligible)), 200))
    train_mask = np.array([i not in hidden_indices for i in range(len(eligible))])
    hidden_mask = ~train_mask
    observed = eligible.loc[train_mask].copy()
    truth = values[hidden_mask]
    target = eligible.loc[hidden_mask].copy()
    global_mean = observed["monthly_charges_inr"].mean()
    global_median = observed["monthly_charges_inr"].median()
    plan_medians = observed.groupby("plan_id")["monthly_charges_inr"].median()
    predictions = {
        "global_mean": np.repeat(global_mean, len(target)),
        "global_median": np.repeat(global_median, len(target)),
        "plan_median": target["plan_id"].map(plan_medians).to_numpy(dtype=float),
    }
    return pd.DataFrame([
        {"strategy": name, "mae_inr": float(np.mean(np.abs(pred - truth)))}
        for name, pred in predictions.items()
    ])


def _write_clean_run(raw, plans):
    clean, rejects, exact_dropped, stale_dropped = clean_subscribers(raw, plans)
    clean_dir = DATA / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(clean_dir / "subscribers.csv", index=False)
    tickets, usage, orphan_rows = clean_other_sources(clean)
    tickets.to_csv(clean_dir / "tickets.csv", index=False)
    usage.to_csv(clean_dir / "monthly_usage.csv", index=False)
    all_rejects = rejects + orphan_rows
    return clean, tickets, usage, all_rejects, exact_dropped, stale_dropped


def main():
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(DATA / "raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv(DATA / "plans.csv", dtype=str, keep_default_na=False)
    audit_subscribers(raw, plans).to_csv(OUT / "audit_report.csv", index=False)
    first = _write_clean_run(raw, plans)
    hash_one = hashlib.sha256((DATA / "clean" / "subscribers.csv").read_bytes()).hexdigest()
    second = _write_clean_run(raw, plans)
    hash_two = hashlib.sha256((DATA / "clean" / "subscribers.csv").read_bytes()).hexdigest()
    clean, tickets, usage, rejects, exact_dropped, stale_dropped = second
    pd.DataFrame(rejects, columns=["entity", "record_id", "reason"]).to_csv(OUT / "rejected_rows.csv", index=False)
    imputation_experiment(clean).to_csv(OUT / "imputation_experiment.csv", index=False)
    log = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": sum(row["entity"] == "subscriber" for row in rejects),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
        "subscribers_out": len(clean), "tickets_out": len(tickets), "usage_rows_out": len(usage),
        "rejected_tickets": sum(row["entity"] == "ticket" for row in rejects),
        "rejected_usage_rows": sum(row["entity"] == "monthly_usage" for row in rejects),
        "sha256_run1": hash_one, "sha256_run2": hash_two,
    }
    (OUT / "clean_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    validate_all()


if __name__ == "__main__":
    main()
