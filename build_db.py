"""Build the constrained SQLite database and verify constraints and defaults."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "care.db"


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_tables(con):
    con.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
    for table in ("tickets", "monthly_usage", "subscribers", "agents", "plans"):
        con.execute(f"DELETE FROM {table}")
    plans = pd.read_csv(ROOT / "data" / "plans.csv")
    agents = pd.read_csv(ROOT / "data" / "agents.csv")
    subs = pd.read_csv(ROOT / "data" / "clean" / "subscribers.csv", keep_default_na=False)
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv", keep_default_na=False)
    usage = pd.read_csv(ROOT / "data" / "clean" / "monthly_usage.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)
    agents.to_sql("agents", con, if_exists="append", index=False)
    subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0}).astype(int)
    columns = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
        "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
        "cancellation_reason", "retention_offer_declined", "churned",
    ]
    subs[columns].to_sql("subscribers", con, if_exists="append", index=False)
    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    tickets[["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
             "city", "agent_id", "resolution_hours", "text"]].to_sql(
        "tickets", con, if_exists="append", index=False
    )
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)


def constraint_tests(con):
    base = (
        "subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,"
        "support_calls_30d,autopay,signup_date,cancellation_reason,retention_offer_declined,churned"
    )
    cases = [
        ("fk_unknown_plan",
         f"INSERT INTO subscribers ({base}) VALUES ('XPLAN','Test','9000000001','Delhi','P99','month-to-month',1,299,0,0,'2026-01-01','',0,0)"),
        ("pk_duplicate",
         f"INSERT INTO subscribers ({base}) VALUES ('S0001','Test','9000000002','Delhi','P01','month-to-month',1,299,0,0,'2026-01-01','',0,0)"),
        ("unique_phone",
         f"INSERT INTO subscribers ({base}) SELECT 'XPHONE','Test',phone,'Delhi','P01','month-to-month',1,299,0,0,'2026-01-01','',0,0 FROM subscribers LIMIT 1"),
        ("not_null_name",
         f"INSERT INTO subscribers ({base}) VALUES ('XNAME',NULL,'9000000003','Delhi','P01','month-to-month',1,299,0,0,'2026-01-01','',0,0)"),
        ("fk_unknown_subscriber",
         "INSERT INTO tickets (ticket_id,subscriber_id,created_at,category,channel,priority,city,agent_id,text) "
         "VALUES ('XFK','S9999','2026-10-01','billing','app','High','Delhi','A01','test')"),
    ]
    results = []
    for name, sql in cases:
        con.execute("SAVEPOINT constraint_case")
        try:
            con.execute(sql)
            results.append({"test": name, "raised": False, "message": "no error"})
        except sqlite3.IntegrityError as exc:
            results.append({"test": name, "raised": True, "message": str(exc)})
        finally:
            con.execute("ROLLBACK TO constraint_case")
            con.execute("RELEASE constraint_case")

    con.execute("SAVEPOINT defaults_case")
    try:
        con.execute(
            f"INSERT INTO subscribers ({base}) VALUES "
            "('XDEFAULT','Test','9000000004','Delhi','P01','month-to-month',1,299,0,0,'2026-01-01','',0,0)"
        )
        country, calls = con.execute(
            "SELECT country,support_calls_30d FROM subscribers WHERE subscriber_id='XDEFAULT'"
        ).fetchone()
        results.append({"test": "defaults", "raised": False,
                        "message": f"country={country};support_calls_30d={calls}"})
    finally:
        con.execute("ROLLBACK TO defaults_case")
        con.execute("RELEASE defaults_case")
    return results


def main():
    (ROOT / "outputs").mkdir(exist_ok=True)
    with connect() as con:
        load_tables(con)
        tests = constraint_tests(con)
        counts = [{"table": table, "rows": con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]}
                  for table in ("plans", "subscribers", "agents", "tickets", "monthly_usage")]
    pd.DataFrame(counts).to_csv(ROOT / "outputs" / "db_counts.csv", index=False)
    pd.DataFrame(tests, columns=["test", "raised", "message"]).to_csv(
        ROOT / "outputs" / "constraint_tests.csv", index=False
    )


if __name__ == "__main__":
    main()
