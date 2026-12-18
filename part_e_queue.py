"""Compare urgency-only and churn-risk-aware queues."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main():
    out = ROOT / "outputs"
    extractions = pd.read_csv(out / "extraction_results.csv", keep_default_na=False)
    extractions = extractions.loc[extractions.status == "accepted"].copy()
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv", keep_default_na=False)
    scores = pd.read_csv(out / "churn_scores.csv")
    features = pd.read_csv(out / "subscriber_features.csv", keep_default_na=False)
    merged = (extractions.merge(tickets[["ticket_id", "subscriber_id", "created_at"]],
                               on="ticket_id", how="inner")
              .merge(scores, on="subscriber_id", how="inner")
              .merge(features[["subscriber_id", "churned"]], on="subscriber_id", how="inner"))
    merged["urgency_rank"] = merged["urgency"].map(URGENCY_ORDER)
    merged["risk_rank"] = merged["risk_band"].map(RISK_ORDER)
    urgency_only = merged.sort_values(
        ["urgency_rank", "created_at", "ticket_id"], kind="stable"
    ).head(25)
    risk_aware = merged.sort_values(
        ["urgency_rank", "risk_rank", "created_at", "ticket_id"], kind="stable"
    ).head(25)
    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band",
                "churn_probability"]].to_csv(out / "priority_queue.csv", index=False)
    base_rate = float(features["churned"].astype(int).mean())
    urgency_distinct = urgency_only.drop_duplicates("subscriber_id")
    risk_distinct = risk_aware.drop_duplicates("subscriber_id")
    urgency_rate = float(urgency_distinct["churned"].astype(int).mean())
    risk_rate = float(risk_distinct["churned"].astype(int).mean())
    result = {
        "base_churn_rate": base_rate,
        "urgency_only_distinct_subscribers": int(len(urgency_distinct)),
        "urgency_only_churn_rate": urgency_rate,
        "risk_aware_distinct_subscribers": int(len(risk_distinct)),
        "risk_aware_churn_rate": risk_rate,
        "risk_aware_lift": risk_rate / base_rate,
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    (out / "queue_evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
